# Candide pretraining — decision log and ground-truth index

Working log for the ERC ModERN Candide effort (Nov 2026). Each entry: date,
decision, the rule it was decided by, the evidence, and where the evidence
lives. Numbers here must match a file under `results/` or a W&B run; when a
number has no file yet, it is marked **[no file]** and listed in
"Evidence still to commit" at the end. This file is the source the reference
document (`docs/reference/`, Overleaf) is written from: prose may be
rewritten, numbers and dates may not be changed without a new entry.

Machines: obtic1 (data, `/data/pretrain_candide`), obtic-gpu1 (one A40 46 GB,
training). Code: `github.com/Clemspace/Candide`, branch `refactor/composition-architecture`.
Release policy: the corpus is closed and not released; trained models are
released by ERC ModERN.

---

## 1. Data

### 1.1 Extraction (TEI -> text) — fixed 2026-11-10
- `scripts/extract_tei.py` replaces the previous extraction script. Three bugs in the old one:
  (1) the tail of a skipped element was emitted twice; (2) nested `<p>` were emitted
  once per level; (3) press files were dropped when their first 2,000 characters matched
  another file ("prefix dedup"). (1)+(2) inflated `modern_canon` about 3.3x (76% of its
  text then removed as internal repetition). (3) was not a bug in intent: content dedup
  later shows ~50% of the press is near-duplicate; prefix dedup is now off by default and
  replaced by content dedup (1.3).
- Known limit, not fixed: extraction keeps `<p>` only, so verse in `<l>` is dropped.
  **[to document: share of verse lost per sub-corpus]**
- Tests: `tests/scripts/test_extract_tei.py`.

### 1.2 Inventory and period policy — 2026-11-10
- `scripts/inventory_corpus.py`: TEI header date/genre/author, chars, words,
  function-word language guess per file -> `inventory.csv`, `inventory_summary.json`.
- Policy ("vintage LLM" reading horizon): French; published <= 1800; no lower bound;
  undated files kept. Exclusion = language != fr, or language score < 0.6, or year > 1800:
  19,614 files listed, 15,319 of them among the selected files. Post-1800 was ~1% of
  the corpus (posthumous / 19th-c. / modern editions). Latin: deferred to v3.
- Evidence: `results/2026-11-10/data/inventory_summary.json`, `results/2026-11-10/data/exclude_v2g.count`
  (count only; the list `exclude_v2g.txt` and the command that builds it from `inventory.csv` **[no file in repo]**).

### 1.3 Deduplication v2g — 2026-11-10
- `scripts/dedup_corpus.py`: content-defined sampling of 200-byte windows (rolling hash,
  O(n)); a file is a near-duplicate when >= 80% of its sampled windows occur in earlier
  files (priority: canon, press, dicos, pamphlets, lettres, archive, merged last);
  internal repetition >= 0.3 drops a file; a correction pass restores files whose only
  source was dropped. Clean validation per sub-corpus: shared <= 2%, 0.5% of kept chars.
- Result (`results/2026-11-10/data/dedup_v2g_summary.json`):

| subcorpus | files | chars (M) | kept | near-dup | val files |
|---|---|---|---|---|---|
| modern_canon | 2,788 | 381 | 97.1% | 0.0% | 13 |
| modern_press | 55,701 | 6,339 | 49.1% | 50.6% | 163 |
| modern_dicos | 84 | 269 | 100.0% | 0.0% | 3 |
| modern_pamphlets | 21,208 | 599 | 99.7% | 0.0% | 129 |
| modern_lettres | 39,361 | 84 | 61.7% | 0.0% | 70 |
| modern_archive | 2,379 | 521 | 89.0% | 10.1% | 16 |
| modern_merged | 30,148 | 6,951 | 89.7% | 9.0% | 121 |
| total | 151,669 | 15,143 | 73.3% | 25.7% | 515 |

  (kept + near-dup < 100% where files were excluded by 1.2.)
- `modern_merged` = Glenn Roe's newer corpus with external sources (incl. Hugging Face
  historical data): deduplicated last so that it only adds what the v1 tiers lack.

### 1.4 Tokenizer v2g — 2026-11-10
- The v1 tokenizer is lossy (whitespace/punctuation pre-split + WordPiece decoder:
  "L'Encyclopédie" -> "L ' Encyclopédie"): a blocker for any released model.
- v2g: byte-level BPE, lossless (100% round-trip on validation files), French elision
  pre-split (" l'", " qu'", " lorsqu'"...), NFC only, digits split, vocabulary 32,132
  including 133 specials (pad 0, unk 1, bos 2, eos 3 kept from v1; reserved 4-131;
  [MASK] 132). Trained on 18,237 files / 2,003M chars with a 10% share of OCR-noisy text
  (`modern_archive`), following P.-C. Langlais's 90/10 suggestion. Noisy shares 0 / 0.1 /
  0.3 gave indistinguishable evaluation: the language filter had already removed most
  noisy files. Evidence: `results/2026-11-10/data/tokenizer_v2g.meta.json`;
  tokenizer eval JSON **[no file in repo]**.
- Script and tests: `scripts/train_tokenizer.py`, `tests/scripts/test_train_tokenizer.py`.

### 1.5 Shards v2g — 2026-11-10
- `scripts/prepare_shards.py --manifest dedup_v2g/dedup_manifest.csv`: train 103,910 files
  -> **2,863M tokens** (29 shards); val 515 files -> 14.9M tokens.
- Encyclopédie (separate shard set, `shards_enc`): ARTFL encoding, 17 volumes,
  **74,199 articles, 20.0M words**; train 26.5M tokens (vols 1-16), val 1.5M (vol 17,
  held out to measure the cooldown). Source bug found and handled: two `<index>` tags
  per article left unclosed, which made parsers nest the article inside metadata (78% of
  volume 1 came out empty); `<index>` metadata is saved per article in
  `ENC_volumeNN.articles.tsv` (head, type, author, attribution, domain, POS).
  `encyclopediana.xml` (a different work) is excluded.
- Canon cooldown set (`shards_canon`): `modern_canon` files of the v2g manifest. **[token count pending]**
- Unique training tokens for sizing: 2,863M + 26.5M = **2.89B**.

### 1.6 Duplication audit of the v1 shards — 2026-11-09
- `scripts/dup_audit.py` (50-token k-grams, 1/32 content-defined sample): 36% of
  training 50-grams repeated; top repeat (Gospel of Nicodemus) ~470x; the v1 validation
  shard was 55% internally repeated. This invalidated the v1 validation loss as a
  decision metric (-> 2.3). Evidence: `results/2026-11-09/dup_audit_v1.json`.

## 2. Architecture pilot (GPT+ vs anGPT)

- Arms: GPT+ = pre-norm RMSNorm, GQA, SwiGLU, QK-norm, untied head (Qwen3-like);
  anGPT = approximately normalized transformer (LERP residuals, unit-ball weight rows).
  Pilot shape 8L x 768, 118.6M params, v1 tokenizer and v1 shards.
- Rule (fixed before stage 2): adopt anGPT only if better by > 2x the seed spread at
  comparable wall-clock; otherwise GPT+ (the release format).

### 2.1 Stage 1b LR sweep (100M tokens, v1 validation) — 2026-11-08/09
| arm | LR | final val loss |
|---|---|---|
| GPT+ | 6e-4 / **1.2e-3** / 2.4e-3 | 3.650 / **3.556** / 3.580 |
| anGPT | 2e-3 / 4e-3 / **8e-3** / 1.6e-2 | 3.682 / 3.646 / **3.580** / 3.736 |
- Predictions written before the sweep were wrong (all of them). Evidence: W&B group `lr-sweep` **[export not in repo]**.
- 2026-11-07: global window shuffle replaced sequential shard reading; it removed a loss
  collapse at step ~340 and cut anGPT's clipped steps from 37-79% to 7-10%.

### 2.2 Stage 2 (300M tokens, seeds 1 and 2) — 2026-11-09/10
- On the v1 validation: anGPT lower by ~0.28. On fresh text (memorization probe,
  bucket "seen once"): GPT+ lower by 0.18 (s1) and 0.17 (s2).
- Prediction written before stage 2 (anGPT 0.15 nats lower): wrong in sign on held-out text.
- The GPT+ validation plateau/rise after ~2k steps is explained by memorizing corpus
  duplicates (1.6) evaluated on a duplicated validation shard.
- Evidence: `results/2026-11-09/memprobe_s1.json`, `results/2026-11-10/memprobe_s2.json`
  (`scripts/memorization_probe.py`); W&B group stage 2 **[export not in repo]**.

### 2.3 Decision on clean validation — 2026-11-10
- Deferral recorded 2026-11-09 because of 1.6; rule fixed 2026-11-10: same 2x-spread rule
  on a clean validation sample (`shards_v1f/val`, deduplicated, v1 tokenizer to match the checkpoints).
- `results/2026-11-10/rescore_v1f.json`: GPT+ 3.6349 / 3.6362; anGPT 3.8046 / 3.7994.
  Gap 0.166 nats vs threshold ~0.010. **GPT+ adopted.**
- Caveat: LRs were selected on the contaminated v1 validation.

## 3. Optimizers (code, 2026-11-09; commit a3081d3)
- Muon (Newton-Schulz quintic, Nesterov, match_rms scaling, AdamW inside for
  embeddings/head/1-D), AdEMAMix (paper update, alpha/beta3 warmups), AdamW/SGD as torch
  subclasses (fused on CUDA). Correctness tests: `tests/training/optimizers/`.

## 4. Full run v2g (in progress)

### 4.1 Sizing — 2026-11-10
- `scripts/size_model.py` (Muennighoff et al. 2023 data-constrained law, Eq. 17; only the
  N/D split is used; constants fitted on C4). Inputs: 2.89B unique tokens, 48 A40-hours,
  15.7 TFLOP/s achieved (118.6M params at 22k tok/s, measured before the server reboot).
  Output: N ~ 149M, D ~ 3.03B tokens = 1.03 epochs -> **compute-bound, not data-bound**.
  Optimum flat: half/double params cost +0.044 / +0.078 nats (C4 law).
- Shape: 18L x 768, 12 heads (4 KV), SwiGLU d_ff 2304, tied embeddings, 148.6M params.
- Provisional: max_steps 46,305 and keep_steps, to be reset from measured throughput.
- **Superseded by 4.5 (2026-11-10 evening)**: the 15.7 TFLOP/s input was an eager measurement on a
  shared server; with the measured throughput the run is no longer compute-bound and the shape changes.

### 4.2 Schedule and data mix — 2026-11-10
- WSD, 1000 warmup steps, 1-sqrt cooldown over the last 20% (Hägele et al. 2024),
  `pre_cooldown.pt` kept as branch point for scaling-law cooldowns.
- Mix (`configs/full/gptplus_v2g.yaml`): stable {main 0.988, enc 0.012}; cooldown
  {main 0.80, canon 0.15, enc 0.05}. Expected passes: Encyclopédie ~1.1 + ~1.15,
  canon ~0.8 + ~1.0, main ~1.0 (Muennighoff: repetition harmless up to ~4 epochs).
  Annealing on high-quality text: MiniCPM, Llama 3, OLMo 2.
- Extra validation: Encyclopédie vol 17 (`val_enc`), canon (`val_canon`).

### 4.3 LR check (AdamW) — started 2026-11-10 ~15:30
- 100M tokens each, full-run shape and mix, LR 6e-4 and 1.2e-3. Rule: lower final val
  loss wins; if gap < 0.01 nats take 6e-4.
- Result (`results/2026-11-10/lrcheck_v2g.json`): final val loss 4.286 (6e-4), 4.229 (1.2e-3).
  Gap 0.056 > 0.01 -> **1.2e-3** for AdamW. Warmup 153 steps (10% of 1526). Runs were eager (no compile).

### 4.4 Muon check and throughput — 2026-11-10 evening
- `scripts/bench_throughput.py` (AdamW/Muon x compile x micro-batch). Muon at LR 6e-4
  and 1.2e-3 with settings identical to 4.3. Rule: Muon adopted iff its best final loss
  beats AdamW's best by > 0.01 nats and its per-step overhead is < 10%.
  Literature: Muon/SOAP ~1.4x over tuned AdamW at 0.1B, ~1.1x at 1.2B (Wen et al. 2025).
- Result (`results/2026-11-10/lrcheck_v2g.json`, `bench_a40.json`): Muon final val loss 4.160 (6e-4),
  4.078 (1.2e-3); AdamW best 4.229. Muon ahead by 0.13 (6e-4) and 0.15 (1.2e-3), same ordering on
  `val_enc` and `val_canon`. Overhead < 10% (4.5). Both conditions met -> **Muon adopted**.
- Caveats: one seed, no noise estimate; AdamW runs eager, Muon runs compiled; 100M tokens is ~2% of
  the full run, and the literature above reports the advantage shrinking with scale.

### 4.5 Throughput (A40, 148.6M, 65,536 tokens/step) — 2026-11-10
- `results/2026-11-10/bench_a40.json`: eager 26.3k tok/s (AdamW, mb 8); torch.compile
  44.8k (mb 32, 31.7 GiB) = 1.7x. Muon per-step overhead: 2.8-3.0% eager, 4.5-4.7% compiled
  (rule 4.4: < 10%, met).
- Achieved 39.9 TFLOP/s (6N) vs 15.7 assumed in 4.1 (pilot measured on a shared server,
  eager). The `tflops` column of the bench file uses 6N plus an attention term (47.5 for the
  same row); the 6N convention is the one used for sizing. Parameter count and `size_model.py`
  output **[no file in repo]**.
- Re-sizing at 48 GPU-h: 29L x 768, 224M params, 5.05B tokens, 1.75 epochs
  (36 GPU-h: 26L, 204M, 1.48 epochs). Width unchanged (768).
- Shape (2026-11-10 19:22): go with 29L x 768 unless a better shape is found. Considered:
  ~21L x 896 and ~16L x 1024 at equal parameters; no quality gain expected from the literature
  (Levine et al. 2020 fit gives 23L x 555 at 125M and 32L x 886 at 350M; Petty et al. 2023),
  and a width change discards the LR evidence. Would reconsider if a wider shape benches > 10%
  faster in tok/s at equal parameters.
- Not established: that the LR selected at 18L transfers to 29L. Depth transfer is not guaranteed
  without depth-scaled residual branches (Bordelon et al. 2023; Dey et al. 2025) -> recheck at the
  final depth (4.6). Micro-batch 32 peaks at 31.7 GiB at 18L and may not fit at 29L (mb 16 costs ~3%).
- Inductor falls back for the complex-number RoPE ops: a real-valued RoPE would be
  faster and is the same change the HF conversion needs. It changes throughput, hence the sizing:
  do it and re-bench before fixing the shape.

### 4.6 Muon LR, 18L, 100M tokens — 2026-11-10 ~20:00
- Added outside the plan of 4.4 because the highest LR tested won for both optimizers.
  No prediction written before launch.
- Result (`results/2026-11-10/lrcheck_v2g.json`): Muon 2.4e-3 final val loss 4.040
  (`val_enc` 3.131, `val_canon` 3.502). Gain from doubling: 0.082 (6e-4 -> 1.2e-3), 0.038
  (1.2e-3 -> 2.4e-3). Optimum still not bracketed at this horizon.
- The lead of 2.4e-3 over 1.2e-3 shrinks through the stable phase (0.105 at step 250, 0.022 at
  step 1250) and widens only in the cooldown: a short check favours a higher LR than a long run.
- Decision: stop the 18L sweep. Muon LR is in [1.2e-3, 2.4e-3] or slightly above.
- Next (one experiment, prediction to be written first): 1.2e-3 vs 2.4e-3 at the final shape,
  ~500M tokens. It covers depth transfer and horizon. Done: 4.7 (run before the RoPE change, not after).

### 4.7 Depth and horizon check: Muon LR at 29L, 500M tokens — 2026-11-10 21:38 to 2026-11-11 07:10
- Setup: 29L x 768, Muon, compiled, micro-batch 16, 7,630 steps (500M tokens), WSD with warmup 763
  and cooldown from step 6,104, seed 1, code `fd7e528`. Two runs, 5.25 h each.
- Rule (proposed 2026-11-10 21:35, same form as 4.3): lower final val loss wins; if the gap
  is < 0.01, take 1.2e-3. **No prediction was written before launch** (second time; 4.6).
- Result (`results/2026-11-11/depthcheck_29l.json`): final val loss 3.559 (2.4e-3), 3.577 (1.2e-3);
  gap 0.018 > 0.01 -> by the rule, **2.4e-3**. Same ordering on `val_enc` (2.681 vs 2.697) and
  `val_canon` (3.015 vs 3.038).
- Shape of the curves: 2.4e-3 leads until ~step 3,000, then 1.2e-3 leads through the rest of the
  stable phase, by a growing margin (0.006, 0.014, 0.022 at steps 4,000, 5,000, 6,000). The cooldown
  reverses it: it is worth 0.247 to 2.4e-3 and 0.207 to 1.2e-3. Stable-phase loss is therefore not a
  guide to the final loss, and intermediate checkpoints understate the model.
- Depth transfer: both rates train stably at 29L without depth-scaled initialisation (gradient norm
  flat, no divergence), and the ordering after cooldown is the same as at 18L. The post-cooldown
  advantage of the higher rate is smaller here (0.018 at 500M tokens, 29L) than in 4.6 (0.038 at
  100M tokens, 18L); the two differ in depth and horizon, so the trend is suggestive only.
- Throughput: 27.2k tok/s (Muon, mb 16, 29L); 26.4k effective with evaluation every 1,000 steps
  (3% overhead). At this rate 48 GPU-h buy ~4.6B tokens (1.6 passes), not the 5.05B of 4.5.
- Caveats: one seed per rate, no noise estimate; horizon is 10% of the full run.
- Decided 2026-11-11 09:23 (proposals accepted without change):
  (a) full-run LR 2.4e-3, by the rule;
  (b) initialisation left unchanged: no instability at 29L, and a change would need the rate rechecked;
  (c) shape frozen at 29L x 768: throughput gains go to tokens, not to layers, so that this check
      stays valid for the model that is trained.

### 4.8 Full run: throughput fixes, final configuration, prediction — 2026-11-11
- Real-valued RoPE (commit `b17f2ce`): same rotation without complex numbers, equality tests against
  the complex version. +5.3% compiled at 18L (`results/2026-11-11/bench_a40_realrope.json`).
- Declared causality: the decoder passed an explicit causal mask to the attention kernel; it now
  declares `is_causal` when no other mask and no cache are involved. Kernel alone, A40,
  (16, 12, 1024, 64), forward + backward: 8.34 ms masked, 3.59 ms declared
  (`scripts/bench_sdpa_causal.py`). Tests: equality with the explicit mask, no dependence on future
  tokens, cached decoding unchanged.
- Throughput at the full-run shape (224.3M, Muon, compiled, mb 16):
  **37.5k tok/s**, 23.6 GiB (`results/2026-11-11/bench_a40_causal.json`); it was 27.2k in 4.7. mb 32
  does not fit.
- Steps: **95,000** (6.23B tokens, ~47 h with evaluation every 2,000 steps). This is ~2.1 passes over
  the main corpus, more than the 1.75 of 4.5: the gain was put into tokens because the shape is
  frozen (4.7c). Checkpoint kept at 62,000, where the cooldown of a 77,500-step run (5.08B tokens,
  the 4.5 sizing) would start, so that the shorter run can be branched later for comparison.
- Mix (decided 09:23: rescale to keep the passes intended in 4.2 at the new token budget).
  Stable phase (4.98B tokens) {main 0.994, enc 0.006}; cooldown (1.25B tokens)
  {main 0.90, canon 0.075, enc 0.025}. Expected passes: Encyclopédie ~1.1 + ~1.2; canon ~1.0 in the
  cooldown (canon size inferred from 4.2 as ~90M tokens, **[token count pending]**, 1.5); main ~2.1.
  The canon share was rescaled by the same logic as the Encyclopédie; only the Encyclopédie was
  discussed explicitly.
- Config: `configs/full/gptplus_v2g.yaml`.
- Prediction (Clément, before launch): final val loss **3.08** (first written 2.98 at 09:23, revised
  09:35 before launch after being shown that it implied twice the drop predicted for the other two
  sets); Encyclopédie vol. 17 **2.42**; canon **2.70**. Written when the plan was 72,000 steps (4.7B
  tokens); the run was then extended to 95,000. Reference: 3.559 / 2.681 / 3.015 at 500M tokens (4.7).
  For comparison, Claude's guess for val: ~3.12.
- Pre-release: memorization probe (`scripts/memorization_probe.py`, "extracted") on the final
  checkpoint and on the 62,000 branch if run: more passes, more memorisation to check. **[pending]**

### 4.9 Full run: result — 2026-11-11 09:45 to 2026-11-13 09:07
- `results/2026-11-13/fullrun_v2g.json` (W&B run `qq2gik3r`, code `64aae80`). 95,000 steps, 6.23B tokens,
  47.4 h; 37.1k tok/s while training, 36.5k with evaluation (1.5% overhead). No interruption, no
  non-finite loss; gradient norm flat at 0.14 through the stable phase.
- Final loss: **val 3.166, Encyclopédie vol. 17 2.371, canon 2.665**.
- Prediction (4.8) against outcome: val 3.08 predicted, 3.166 observed (0.086 too optimistic;
  Claude's 3.12 was 0.046 too optimistic); Encyclopédie 2.42 predicted, 2.371 observed; canon 2.70
  predicted, 2.665 observed. Against the 500M-token run (4.7) val fell by 0.39, Encyclopédie by 0.31,
  canon by 0.35: the objection raised before launch, that the two up-weighted sets should fall at
  least as much as val, was wrong.
- Shape of the run: the stable phase saturates. Val is 3.600 at step 48,000, 3.593 at 62,000 and
  3.585 at 76,000: 0.016 nats for the last 28,000 stable steps (1.8B tokens, ~14 h). The cooldown
  then gives 0.419 (val), 0.412 (Encyclopédie) and 0.443 (canon), against 0.247 for the 1,526-step
  cooldown of 4.7. More than half of the improvement over the 500M-token run comes from the cooldown.
- No sign of overfitting from the second pass: the gap between val and training loss stays at
  0.04-0.05 through the stable phase, with no step at the start of the second pass (~step 44,000). It
  widens to ~0.07-0.09 in the cooldown, when the training mix shifts to the two lower-loss sets, so
  the widening is not evidence either way. The memorization probe is the test. **[pending]**
- Check on the declared-causality change: val 4.108 at step 2,000, against 4.09 at the same step of
  4.7 before the change. No leak of future tokens.
- Not established by this run: one seed; no AdamW run and no 1.2e-3 run of this length.
- Next (one experiment, prediction first): cooldown branched from step 62,000 to 77,500 (4.8), ~7.6 h.
  It tests whether the last 14,000 stable steps bought anything. Done: 4.10.

### 4.10 Shorter run branched from step 62,000 — 2026-11-13 11:16 to 19:04
- `results/2026-11-14/branch62k_v2g.json` (W&B run `pjca2f5s`, code `8cef5fa`): cooldown from the full
  run's checkpoint at step 62,000 to step 77,500 (5.08B tokens, 1.75 passes), 7.8 h.
- Result: **val 3.186, Encyclopédie vol. 17 2.386, canon 2.680**, against 3.166 / 2.371 / 2.665 for
  the full run: +0.020 / +0.014 / +0.015 with 18% fewer tokens.
- Prediction: none written by Clément before launch (third time). Claude's, written 2026-11-13
  10:22: within 0.02 of 3.166. Observed difference 0.0197: held, at the edge.
- Reading: the 17,500 extra steps of the full run (1.15B tokens, 8.7 h) bought 0.020 nats. About
  0.009 of it is the stable phase from 62,000 to 76,000; the rest is the longer cooldown (19,000
  steps against 15,500; gain 0.419 against 0.408). Confirms 4.9: at 2.4e-3 the stable phase had
  saturated by ~step 48,000 to 62,000.
- Not tested: whether the same budget with an earlier or longer cooldown, or a lower stable rate,
  would end lower than 3.166. That is the question for the next decoder run, and for the encoder
  schedule.
- Incident: the first launch (10:01) resumed the full run's W&B run (the id travels in the
  checkpoint). Its steps were refused, and the full run's W&B name and config were overwritten; W&B
  now shows run `qq2gik3r` as killed with max_steps 77,500. Fixed in `c4e9e32` + `8cef5fa` (a checkpoint
  from another output directory starts a new W&B run). The full run's numbers were exported before
  the incident and are unaffected.
- Which checkpoint is released (95,000 or 77,500) is decided by the memorization probe on both. **[pending]**

### 4.11 Branch from step 48,000, longer cooldown — 2026-11-15 ~21:00 to 2026-11-16 ~22:15
- `results/2026-11-16/branch48k_v2g.json` (from the W&B run summary; history and code commit still to
  export). Cooldown from the full run's step 48,000 to 77,500: 29,500 steps, 38% of the run, against
  15,500 for 4.10 and 19,000 for 4.9. Same token budget as 4.10 (5.08B).
- Result: **val 3.158, Encyclopédie vol. 17 2.357, canon 2.653**, against 3.186 / 2.386 / 2.680 for
  4.10 and 3.166 / 2.371 / 2.665 for the full run.
- Predictions. Clément, 2026-11-16 20:46 (rule fixed 20:58, after launch, before any cooldown
  evaluation): 3.186, "linear in total tokens: same tokens, same loss". Wrong by 0.027. Claude,
  2026-11-15 20:13: 3.16 +- 0.01. Held. Decision rule written 2026-11-16 23:30 for the encoder:
  val <= 3.173 means a 40% cooldown, otherwise 20%. Result: 40% (6.5).
- Reading: at equal budget, doubling the cooldown is worth 0.027 nats; the token count does not
  decide. Against the full run the branch is 0.007 lower with 18% fewer tokens, one seed: "at least
  as good" is established, "better" is not. The Encyclopédie and canon gains are flattered: the mix
  switches to those two sets at cooldown start, so a longer cooldown re-reads them more often.
- Wall time 25.2 h: the GPU was shared with the encoder bench and LR checks and another job for part
  of the run. Not a throughput figure.
- Release candidate: this checkpoint, subject to the memorization probe, which matters more here
  because of the extra passes over the canon. **[pending]**

## 5. Open questions and missing pieces (for the reference document)
- Cross-tokenizer comparison: v2g losses are not comparable with v1 losses (tokenizer,
  validation set, shape all changed). Needed: bits per character on identical documents.
- Evaluation chapter: POS on FreEM_LPM done for the encoder (6.6, 7); decoder claim A and the
  memorization probe done (8.1, 8.2); OCR ranking (D) to run; B and C declared next (8.4).
- Release: extraction/memorization test before release, threshold to agree with partners;
  Hugging Face conversion (our RoPE rotates interleaved pairs: q/k rows need a per-head
  permutation; check with a logits-equality test).
- Encoder: see section 6.
- Corpus: verse lost to `<p>`-only extraction; noisy French files kept out; dictionary
  editions; Latin (v3).
- Data-constrained regime (if compute grows ~10x, e.g. SCAI access): high weight decay,
  ensembles + distillation (Kim et al. 2025), diffusion LMs for many epochs (Prabhudesai et al. 2025).

## 6. Encoder v2g (2026-11-15 to 2026-11-18)

### 6.1 Trainer port and configuration
- `train_encoder18c.py` gets what the decoder trainer gained: the shared warmup-stable-decay schedule
  (cosine kept and tested equal to the old formula), `torch.compile`, checkpoint retention
  (`keep_last`, `keep_steps`), a stop on non-finite loss, a training mix over several shard roots,
  and extra validation sets. Config `configs/full/encoder_v2g.yaml`: ModernBERT-base architecture
  (22 layers, width 768, local attention 128 with a global layer every 3), 135.6M parameters,
  tokenizer v2g, 30% masking, AdamW, 65,536 tokens per step.
- Data: `shards_v2g` plus the Encyclopédie (`shards_enc`, volumes 1-16) at 0.9% of the windows, its
  share of the tokens; volume 17 held out as a second validation set (1,479 windows), as for the
  decoder.
- Throughput bench, 2026-11-16 22:57-23:22, 300 steps per micro-batch: 47.8K tok/s (8), 50.8K (16),
  52.7K (32). Micro-batch 32. With QK-norm (6.5): 51.3K.

### 6.2 Learning-rate check — 2026-11-17 00:00-01:20
- 1,526 steps (100M tokens), warmup 150, same schedule shape. Final val: **1e-3: 3.466; 5e-4: 3.550;
  2.5e-4: 3.866** (masked accuracy 0.422 / 0.413 / 0.377). `runs/enc-lrcheck-*.log`.
- Rule fixed before the check: lowest final val; the lower rate if within 0.01. Result: 1e-3, at the
  edge of the range tried.

### 6.3 First launch: instability — 2026-11-17 ~01:30 to ~11:00
- lr 1e-3, no QK-norm, 90,000 steps planned, cooldown from step 72,000 (20%): the 40% rule of
  4.11 was not applied to this launch (irrelevant: it never reached its cooldown). A first gradient
  norm above 10 already at step 19,250 (13). Gradient-norm spikes from about step 25,450 (32, 190,
  2,932, 1,217 within 450 steps; norm otherwise ~0.25), a loss spike to 4.25 at step 25,900, val
  2.672 at step 26,000 with training loss not back to its pre-spike 2.47. Stopped.
- Reading: late spikes at a constant high rate in a model without QK-norm; attention-logit growth is
  the usual cause (Wortsman et al. 2023). Not confirmed: attention logits were not logged.
- Retention had already deleted the last checkpoint before the spikes (step 25,000; `keep_last: 2`
  keeps two). Step 20,000 survived as a `keep_step`. A fork was rejected anyway: QK-norm cannot be
  added to trained weights, and the encoder trainer does not restore its data position on resume.
- Note on the W&B comparison that suggested the rate was wrong: the LR checks warm up over 150 steps
  and the long run over 1,000, and the checks cool down from step ~1,220, so their curves cannot be
  compared step for step.

### 6.4 Second launch, stopped — 2026-11-17 10:40 to ~11:05
- QK-norm with lr 5e-4. Claude chose 5e-4 without the check's numbers, on the argument that short
  checks favour high rates, and set a condition: if 5e-4 was more than 0.05 behind, say so before
  launching. It was 0.083 behind; the run was stopped near step 1,000 and restarted at the check's
  winner.

### 6.5 Third launch — 2026-11-17 11:09 to 2026-11-18 06:39
- W&B `gnkzjfhf`. QK-norm on all 22 layers (checked by parameter count), lr 1e-3, warmup 1,000
  (unchanged across the three launches), 52,000 steps (3.41B tokens, ~1.2 passes), cooldown 1-sqrt
  over the last 40% from step 31,200 (4.11). Expected end 2026-11-18 ~06:00.
- Up to step ~25,000 this run differs from the first launch only by QK-norm: a measured ablation of
  the instability.
- Predictions. Claude, 2026-11-17 11:03: no gradient norm above 10 before the cooldown; val within
  0.02 of the first launch at matched steps up to 20,000. Clément: none written.
- Outcome (ended 2026-11-18 06:39, 19.5 h): **no gradient norm above 10 in 52,000 steps** (first
  launch: 33). First prediction held. The second failed early and in the favourable direction: at
  steps 2,000-6,000 the relaunch was 0.024-0.039 lower than the first launch (3.510 vs 3.549 at
  2,000), within 0.02 from step 8,000 (2.604 vs 2.616 at 20,000).
- Val (masked loss): 2.501 at step 30,000, **2.249 final**; Encyclopédie vol. 17 1.410. The cooldown
  (31,200 to 52,000) gained 0.25, the ten thousand stable steps before it 0.10.

### 6.6 Paper tagging table — 2026-11-25 evening
- `results/2026-11-25/pos_table/` (`scripts/queue_2026-11-25.sh`): final checkpoint, untrained copy,
  D'AlemBERT, CamemBERT; quick (3e-5, 3 epochs) and published (5e-6, 10 epochs) protocols; seeds
  1-3. `summary.json` holds per-run results and the mean and standard deviation over seeds.
- Clean subset, mean of the 16th-18th c., original spelling, mean +- sd over 3 seeds:

| model | quick | published | 16th c. (quick) | 17th c. | 18th c. |
|---|---|---|---|---|---|
| untrained | 88.25 +- 0.23 | 84.48 +- 0.33 | 85.57 | 86.61 | 92.56 |
| CamemBERT | 94.07 +- 0.16 | 93.10 +- 0.13 | 91.53 | 93.88 | 96.78 |
| Candide encoder, final | 95.23 +- 0.16 | 94.76 +- 0.06 | 92.81 | 95.90 | 97.00 |
| D'AlemBERT | 95.73 +- 0.15 | 95.83 +- 0.11 | 93.65 | 96.79 | 96.76 |

- Against D'AlemBERT: **behind by 0.50 (quick) and 1.07 (published)**, every seed agreeing. The
  seed-1 "tie" of the watcher (7.4) was within the seed spread. The gap is in the 16th and 17th
  centuries (-0.84, -0.89); on the 18th Candide is level (+0.24 quick, -0.38 published, on ~1,400
  clean words, +-1 point). D'AlemBERT's corpus covers the 16th-20th centuries and contains the
  FreEM_LPM fine-tuning text; ours stops at 1800 and is mostly 18th century. Its dev lead (98.5 vs
  97.6) is larger than its test lead.
- Against CamemBERT: **ahead by 1.17 (quick) and 1.66 (published)**, every seed agreeing.
- Protocol: the published protocol costs CamemBERT 1.0, Candide 0.5, the untrained copy 3.8, and
  D'AlemBERT nothing. Under it our CamemBERT scores 93.10 against 89.27 published: the protocol
  explains about one point of the published six-point gap, not the rest. The paper says we do not
  reproduce the published CamemBERT score.
- Read-minus-clean stays positive for every model (+0.8 to +2.3): the 21 passages in our corpus are
  easier for all, as in 7.3.
- Predictions. Clément, 2026-11-16: final 96.25. Wrong: 95.23. Claude, 2026-11-15: "the three end
  within half a point". Wrong (CamemBERT 1.7 below D'AlemBERT). Claude: "D'AlemBERT crossed only
  after the cooldown, if at all": not crossed.

## 7. Evaluation: part-of-speech tagging on FreEM_LPM (2026-11-17)

### 7.1 Harness
- `scripts/pos_freem.py`: one encoder fine-tuned with a linear head over mean-pooled subwords, word
  accuracy; Candide checkpoints and Hugging Face models through the same code. Data: FreEM_LPM
  `Models/Train_4` split (train 7,811 sentences, 132,364 words; dev 5,493 words; 50 tags) and the
  out-of-domain test sets: 10 passages per century, genre (theatre, varia) and spelling (original,
  normalised). Headline: mean of the 16th-, 17th- and 18th-century accuracies, original spelling
  (D'AlemBERT's "Avg"). Two protocols: published (5e-6, 10 epochs, D'AlemBERT's) and quick (3e-5,
  3 epochs) for the curve over checkpoints (`scripts/pos_watch.py`).
- Sampling error: ~2,700 words per century, so +-0.75 points at 95% per century and +-0.4 on the
  three-century mean. One seed: a difference under ~0.6 on the mean is not established.

### 7.2 Reproduction of D'AlemBERT
- `results/pos/dalembert_s1.json`, published protocol, seed 1: original spelling 93.55 / 97.00 /
  96.70, mean **95.75**, against 94.02 / 96.16 / 96.62, mean 95.60 published (Gabay et al. 2022);
  normalised mean 95.96 against 95.95. Rule fixed before the run: within 1 point on the mean. The
  harness stands.

### 7.3 Contamination of the test passages
- `results/2026-11-17/overlap_freem.json` (`scripts/overlap_freem.py`, run on obtic1 against the 103,927
  kept training files of the v2g manifest and the Encyclopédie; 60-character folded windows; 10
  positive controls at 100%, no missing file). 21 test passages have more than 5% of their windows
  in the corpus, most at 50-100%: groups up to 38.6% (18th c. varia), 23.9% (17th varia), 17.5%
  (16th varia), 16.7% (18th theatre). Sources are mostly `modern_canon` (Frantext and the
  theatre collection).
- A first run on obtic-gpu1 returned 0% everywhere: the manifest paths do not exist there, and the
  script counted unreadable files as "no overlap". Fixed: it stops when more than 1% of paths are
  missing or unreadable, and carries the positive control.
- Two passages of the 19th-century test set matched; neither is a leak past 1800.
  AUDE_ECOLETRAGIQUE is at 100% in `modern_canon/theatre18_clean_AUDE_ECOLETRAGIQUE_clean.txt`: FreEM
  files it under 1802, our copy is the 1798 edition (checked by Clément, 2026-11-17), so it is in
  period. GENLIS_BELLEETLABETE_1829 is at 51% in a Gallica *Théâtre d'éducation* file, probably the
  1779-1780 text reprinted. **[verify Genlis]**
- The reverse holds for D'AlemBERT: all of FreEM_LPM, including the fine-tuning and dev text, is in
  its pretraining corpus (Gabay et al. 2022). It may contribute to its dev lead (98.7 against
  97.5-97.8 for Candide checkpoints).
- Rule: every model is reported on all passages and on the clean subset (passages under 5%),
  `pos_freem.py --overlap`.

### 7.4 Results, quick protocol, seed 1
`results/2026-11-17/pos/summary.json` (`scripts/pos_summary.py`). Mean over 16th-18th c., original
spelling; "read - clean" is pooled accuracy on the 21 passages found in our corpus minus on the
others.

| model | all | clean | read - clean |
|---|---|---|---|
| Candide encoder, untrained (same init) | 88.52 | 88.37 | +2.32 |
| step 1,000 (65M tokens) | 94.34 | 94.23 | +1.78 |
| step 2,000 | 94.64 | 94.63 | +1.30 |
| step 5,000 | 94.95 | 94.75 | +1.82 |
| step 10,000 | 95.02 | 94.96 | +1.30 |
| step 20,000 (1.3B tokens) | 95.13 | 95.13 | +1.25 |
| CamemBERT-base | 94.27 | 94.30 | +1.14 |
| D'AlemBERT | 95.63 | 95.55 | +1.01 |

- Pretraining is worth ~6.6 points over the untrained floor; 5.8 of them come in the first 65M
  tokens, and steps 1,000 to 20,000 add 0.8. At 20,000 the encoder is 0.4 behind D'AlemBERT on the
  clean mean, inside one-seed noise. The cooldown (from 31,200) is still to come; for the decoder it
  gave more than half of the final gain.
- The passages found in our corpus are easier for every model, the untrained one and the two
  baselines included (+1.0 to +2.3): they are canonical printed texts. The difference is not a
  memorization effect; Candide's excess over the baselines is at most ~0.8 and not resolved by one
  seed. The clean column is the comparison the paper makes.
- CamemBERT scores 94.27 here and 89.27 in the D'AlemBERT paper (published protocol), while
  D'AlemBERT barely moves (95.63 here, 95.75 at 5e-6). Hypothesis: the low rate handicaps
  CamemBERT. Tested in 6.6: it explains about one point of the six, not the rest.
- Predictions. Claude, 2026-11-17 12:01: untrained floor 88-91. Held (88.52). Claude, 2026-11-15:
  "the three models end within half a point; CamemBERT crossed before 10k steps". Crossed at 1,000:
  held, trivially; the first part waits for the final checkpoint. Clément, 2026-11-16: final 96.25%;
  CamemBERT crossed at 30k steps or later (wrong: by step 1,000); D'AlemBERT at 50k or later
  (pending).

### 7.5 Curve to the final checkpoint (watcher, quick protocol, seed 1)
- Clean mean: 94.23 (1,000), 94.96 (10,000), 95.13 (20,000), 95.06 (30,000), 94.88 (step 31,200,
  before the cooldown), 95.39 (40,000), 95.41 (final). Flat from 10,000 to the cooldown; the
  cooldown adds ~0.5, close to one-seed noise, while the masked loss falls 0.25. Fine-tuning on
  132,000 labelled words does most of the work, which bounds what this task can say about
  pretraining.

### 7.6 Why the encoder trails D'AlemBERT — 2026-11-26
Question (Clément, 12:03): with more data and a newer architecture, why only level with D'AlemBERT
or behind; was something missed or broken? Checks, each with a prediction written before it ran.
- **Tokenizer fragmentation** (`scripts/tokenizer_fragmentation.py`,
  `results/2026-11-26/tokenizer_fragmentation.json`), subword pieces per test word, 16th/17th/18th c.:
  Candide 1.22 / 1.14 / 1.11, D'AlemBERT 1.20 / 1.15 / 1.15, CamemBERT 1.52 / 1.41 / 1.34. Prediction
  (Claude): Candide fragments 16th-17th c. forms more. Wrong: the two period tokenizers are equal.
- **Context length** (`--no-punct-split`, `results/2026-11-26/pos_probe/*_long.json`): longer chunks
  cost both models the same (-1.06 Candide, -1.10 D'AlemBERT), confounded with fewer optimisation steps.
  Prediction (Claude): Candide, trained on long documents, gains from longer context. Wrong.
- **Error analysis** (`--dump-predictions`, `scripts/pos_errors.py`, quick protocol, seed 1, clean
  subset): words only Candide gets wrong are 36% absent from the fine-tuning text, against 12.8% of
  all test words; they are mostly 16th-17th c. forms defaulted to `NOMcom`. Words only D'AlemBERT gets
  wrong are frequent function words (personal *il* tagged impersonal, *en*). Net, Candide loses 14
  words on the 17th c. and 8 on the 16th, and gains 10 on the 18th. **[commit]**
  `results/2026-11-26/pos_errors.json` from the script (the 12:36 figures came from an inline run).
- Reading: no pipeline fault found. The gap is lexical and period coverage: D'AlemBERT's corpus is
  curated, weighted towards the 17th c. and contains the fine-tuning text; ours is mostly 18th c.
  press. Where both have read the period, Candide is level or ahead, and its errors are not on syntax.
  The targeted fix is continued pretraining on 16th-17th c. text; first measure how much pre-1700 text
  the corpus holds. Not before the deadline.
- What this means for "more data": token count is not period coverage. 3.4B tokens of mostly 18th c.
  OCR'd press teach less about 1600 than D'AlemBERT's 186M curated tokens over 41 epochs.

## 8. Decoder evaluation (2026-11-25)

### 8.1 Bits per byte against modern French models (claim A)
- `results/2026-11-25/bpb_*` (`scripts/score_text.py`, 1,024-token windows, stride 512, same text
  cleaning for all) and `bpb_compare_val.json` (`scripts/bpb_compare.py`, paired bootstrap over
  documents). Held-out set `val_v2g.jsonl`: 515 documents, 56.9 MB.

| | all | 18th c. (304 docs) | 17th c. (22) | undated (186) | Enc. vol. 17 |
|---|---|---|---|---|---|
| Candide, 48k branch | **1.171** | 1.262 | 1.210 | 1.003 | **0.785** |
| Candide, full run | 1.174 | 1.265 | 1.215 | 1.007 | 0.790 |
| CroissantLLM Base, 1.3B | 1.507 | 1.590 | 1.589 | 1.336 | 0.886 |
| GPT-fr small, 124M | 2.183 | 2.370 | 2.143 | 1.876 | 1.363 |
| xz | 2.70 | | | | |

- CroissantLLM minus Candide: **+0.336 [0.310, 0.363]**, worse on 515 of 515 documents and in every
  sub-corpus. GPT-fr: +1.012 [0.889, 1.178], 515 of 515. Both modern models may have seen some of
  these texts: the margins are lower bounds. The 48k branch beats the full run by 0.003 [0.003,
  0.004] on 409 of 515 documents: consistent, negligible.
- Vol. 17: Candide is trained on volumes 1-16, so the margin over CroissantLLM is smaller (0.10).
- Predictions. Claude, 2026-11-15/16: GPT-fr about 0.5 behind, CroissantLLM about 0.25 behind, the
  48k branch within 0.01 of the full run. The first two underestimated the margin (1.0, 0.34); the
  third held. Clément: none.

### 8.2 Memorization (release check)
- `results/2026-11-25/memprobe_v2g.json` (`scripts/memorization_probe.py`, shards_v2g, 50-token
  passages after a 64-token context, 300 per repetition bucket; only 36 passages occur 100+ times in
  the sample).

| reproduced verbatim | seen 1 | 2-9 | 10-99 | 100+ (n=36) |
|---|---|---|---|---|
| 48k branch | 0% | 0% | 22.3% | 97.2% |
| full run | 0% | 0% | 19.7% | 97.2% |

- Proposed release rule (at most 1% among passages seen fewer than 10 times): **passes, 0 of 600**,
  for both. The rule still needs the partners' agreement.
- Predictions. Claude, 2026-11-25: <= 1% below 10 occurrences (held); 10-30% at 100+ (wrong:
  97%); the 48k branch at or above the full run (held: 22.3 vs 19.7 at 10-99).
- What the reproduced passages are (`memprobe_b48k_dump.passages.jsonl`, same seed and passages;
  closed text, kept on the server, not committed; read 2026-11-26): 35 of the 36 passages seen 100+
  times are the English front page Google Books adds to its scans ("This is a digital copy of a book
  that was preserved for generations on library shelves..."). The reproduced passages seen 10-99
  times are boilerplate: runs of page numbers, subscription notices of periodicals, privilege
  notices. No canon prose. **[verify]** counts per kind for 10-99.
- Consequence for the data paper: a 21st-century English text sits inside a corpus bounded at 1800,
  repeated enough to be recited. The language filter keeps a file whose body is French, and the date
  is that of the edition, so the digitiser's preface passes both. To count: files carrying it on
  obtic1 (`grep -rlF "preserved for generations on library shelves"` and the French version over the
  extracted text). **[pending]**

### 8.3 Generation (illustration only)
- Clément, 2026-11-26, with the probe tool on the 48k branch: coherent continuations for in-
  distribution prompts at low temperature, incoherent above ~0.5. Continuations carry the marks of
  the OCR'd press that dominates the corpus: a digit right after the prompt (a flattened footnote
  call: "dont je suis l'auteur 5 a été..."), "i" for "1" ("figure i", "i°", "(i)"), spaces before
  punctuation, period spellings ("appercevoir", "habitans"). Adding a comma to the prompt removes the
  digit: the model has learned where footnote calls fall in printed prose. This contradicts the data
  paper's earlier sentence that the language filter leaves little OCR noise (corrected there).
  Prediction for claim D (Claude,
  2026-11-26 12:30): a model that has learned OCR noise prefers the curated version of a passage
  less often than its loss on clean text would suggest; above 80% of pairs still, but not above 95%.
- Google notice (Clément, obtic1, 2026-11-26 14:41; `results/2026-11-26/google_notice_counts.json`):
  the English notice opens 595 extracted files (455 `modern_merged`, 84 press, 56 archive), the
  French one 6. Joined with the manifest: 489 files carrying it were trained on and 3 sit in the
  validation set; 59 were removed as near-duplicates; 49 were never selected (mostly archive). The
  merged external sources hold the Google Books scans. The 3 validation files put some English
  boilerplate in the bits-per-byte set; negligible against 515 files, noted.

### 8.5 Claim D: curated against OCR — design (2026-11-26 14:50)
- Pairs from the dedup manifest (`scripts/ocr_pairs.py`): a `near_dup` file and its `duplicate_of`,
  one curated and one OCR (defaults: curated `modern_canon`; OCR `modern_archive`, `modern_press`
  and any path with `bpt6k`). Passages of 120 words aligned by word 4-grams unique in both files,
  kept when 0.80 <= difflib ratio < 0.995 (same text, not identical).
- Confound found while writing it: the curated file is the one kept, so the model trained on it and
  never on its OCR twin. A preference for the curated side would partly be recognition. Validation
  files are chosen among kept files sharing <= 2% of windows with other *kept* files, so a
  validation file can still have a removed OCR twin: those pairs (`val`) were seen by neither side
  and are the test. Pairs whose curated side was trained on (`train`) are reported apart, and the
  difference between the two sets measures what having read the text adds.
- Measure: share of pairs where the model gives the curated passage fewer bits per byte (per byte,
  because the two spans can differ in length); also total. Same pairs for GPT-fr and CroissantLLM,
  which have read neither side as far as we know.
- The prediction of 8.3 applies to the `val` set. Added before the run (Claude, 14:50): `train` above
  `val`. If the dry run finds fewer than about 30 `val` file pairs, widening the curated tiers
  (dictionaries, letters) is a decision for Clément, not a default.
- Dry run, 14:41: no file pairs at all. Likely cause: dedup windows are exact 200-byte hashes, which
  recognition errors break, so a curated text and its OCR seldom reach 80% containment. If the link
  table printed by the v2 dry run confirms it (near_dup links almost only within one sub-corpus),
  this is also a data-paper finding: deduplication finds copies of one digitisation, not the same
  text across digitisations, so the near-duplicate shares are lower bounds.
- v2 (15:00): candidate pairs from the TEI inventory (same BnF ark, or same author and title word
  Jaccard >= 0.5), confirmed by the anchor alignment; exposure read per side from the manifest and
  pairs written per exposure set (`<curated>-<ocr>`: train, val, unseen). `val-unseen` is the clean
  test; `train-unseen` adds having read the curated side; `train-train` (both read) is the symmetric
  control. Added before the run (Claude, 15:00): `train-train` within 5 points of `val-unseen`.
- Cut-off: if no exposure set reaches about 100 passages by Fri 27 Nov 12:00, claim D is declared
  as next work in the models paper, like B and C.
- The pair files hold closed text: written under `/data/pretrain_candide/claimD/`, never committed.
  Committed: `pairs.stats.json` and the score summaries (ids are file stems, no text).

### 8.4 Claims B and C
- Minimal pairs (B) and the horizon test (C) are declared as next work: each needs a validated item
  list that cannot be written well before the deadline. Default applied 2026-11-26 09:00 in the
  absence of an answer. **[Clément to confirm]**

## Evidence still to commit (copy into `results/` and reference from the text)
Committed on 2026-11-09/10 under `results/`: inventory summary, dedup summaries (v2g, v1f),
tokenizer meta, extraction stats (v1f per sub-corpus, Encyclopédie), exclusion count, dup audit,
probes (s1, s2), clean rescoring, throughput bench, LR check. Still missing:
- obtic1 `/data/pretrain_candide/`: tokenizer eval JSON (three noisy-share candidates);
  `exclude_v2g.txt` breakdown by reason and the command that builds it; shard metadata
  (token counts per split and sub-corpus for `shards_v2g`, `shards_enc`, `shards_canon`);
  v1 extraction stats (the 3.3x canon inflation).
- GPU server: W&B exports of stage 1b and stage 2 (CSV); `size_model.py` output and
  parameter counts (pilot 118.6M, full run 148.6M, 224M).
- `configs/full/gptplus_v2g.yaml` as used for the LR check (modified, uncommitted on 2026-11-10 21:00).
## 9. Release v1.0.0-dh2027 (2026-11-30)

### 9.1 What was run and what is declared
- Neither cut-off demonstration ran by Sat 28 Nov 12:00 (8.5): the claim D dry run was not done,
  and the anecdote reference set (Alrahabi, about 1,240 anecdotes) was not obtained. Both are
  declared in the models paper with their design; the claim D prediction (8.3, 8.5) stands for
  the future run. The paper no longer says the model "serves a task the project has".

### 9.2 Code freeze
- Branch `dh2027`, tag `v1.0.0-dh2027`, archived at Zenodo; mirrored to the ERC GitLab. The papers
  were submitted on 30 Nov citing this tag; the tag was created on 11 Dec from `probe-tool` as
  pushed at submission (a7f39dd) plus the 26 Nov results and this release kit. Work done on the
  server after submission (trainer, logging, TTS configs, DINAS) is not in the tag.
- Weights: MIT, like the code. Hugging Face: `Clemspace/CandideDecoder` (48k branch) and
  `Clemspace/CandideEncoder`, uploaded from `scripts/export_release.py` output. No Hugging Face
  DOI yet: minting one forbids renaming, transfer to an organisation and making the repo private.
- New for the release: README for DH readers (the framework README moves to
  `docs/framework.md`), `docs/train_your_own.md`, `configs/template/`, `configs/community/`
  (shared configs, datasheet, measurements), `CITATION.cff`, model cards in `docs/model_cards/`.
- `scripts/make_exclude_list.py` rebuilds the exclusion list of 1.2, whose command was never in
  the repo. **[verify]** on obtic1 that it gives 19,614 files from `inventory.csv`; if not, the
  rule of 1.2 is incomplete and the difference is recorded here.
- `scripts/export_release.py`: weights to safetensors with config.json, tokenizer and provenance
  (`release.json`: source sha256, step, commit). The export stops unless reloaded logits equal the
  training checkpoint's exactly (float32, CPU). No pickle in the released files.
- `scripts/check_release.sh`: fails if passage dumps or pair files are tracked; lists large files.
- Known debt, after the deadline: package name `ramanujan`, unused modules (flow, foundation,
  reasoning, demo-llama), `/data/...` defaults in 27 files, sub-corpora set in `prepare_shards.py`
  instead of a config, no CI, no public sample corpus, no transformers integration.

### 9.3 v1.0.1-dh2027: the probe opens the released weights (2026-12-11)
- In v1.0.0 the browser probe opened only training checkpoints (pickled, with optimizer state),
  which are not published, while the models paper says it "runs on the released checkpoints".
  v1.0.1 makes that true: `candide_probe` lists a released decoder directory (as downloaded
  from Hugging Face), loads it with `export_release.load_decoder`, and takes its tokenizer
  from the directory. Released encoder directories are skipped (`release.json` kind).
  Test: `tests/probe/test_probe_release_dir.py`.
- v1.0.0-dh2027 stays as the tag the papers cite; both are released on GitHub and archived.

### 9.4 v1.0.2-dh2027: a public demo of the probe (2026-12-11)
- So that the probe can be tried without installing anything, it runs as a Hugging Face Space
  (`Clemspace/CandideProbe`, Docker, free CPU), built from this tag with the released weights.
- `--public` mode: generation capped at 200 tokens, texts at 20,000 characters, probe sets at 200
  rows, candidates at 20, request bodies at 1 MB; "Save result" downloads the JSON in the browser
  instead of writing on the server; errors carry no traceback; the page says it is a shared CPU
  demo. Test: `tests/probe/test_server.py::test_public_mode_limits_and_download`.
- Limits of the free CPU: generation is slow (no key-value cache, full forward per token); the
  attention and lens views are capped at 160 and 256 tokens already. A GPU Space or a cache in
  the decoding loop are the options if it is used.
