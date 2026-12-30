"""English content of the project summary + defense study guide (rendered by build_study_guide.py)."""

BLOCKS = [
    ("title", "Crop-then-Embed", "Project Summary and Defense Study Guide",
     ["Frozen Foundation-Model Tokens and a Label-Query Attention Head",
      "for Multi-Label Chest X-ray Classification", "",
      "Duong Bao Loc  ·  Hoang Vy Khang", "Advisor: Prof. Naeem Ul Islam",
      "International Bachelor's Program for Informatics, Yuan Ze University", "November 2026"]),
    ("pagebreak",),

    # =============================================================================================
    ("h1", "Part A — What we did"),
    ("h2", "A1. The project in one minute"),
    ("p", "We built a system that reads a frontal chest X-ray and outputs the probability of **14 findings** "
          "(Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, "
          "Consolidation, Edema, Emphysema, Fibrosis, Pleural thickening, Hernia). Instead of fine-tuning a whole "
          "network, we keep a pretrained **foundation model (RAD-DINO) frozen**, run it **once** per image to cache "
          "its patch tokens, and train only a small **label-query attention (LQA) head** with 0.76 M parameters. "
          "In this head every finding has its own learned query that looks for evidence in the relevant part of "
          "the image."),
    ("box", "Headline results", [
        "**NIH ChestX-ray14, official test split (25,596 images):** 0.827 ± 0.001 mean AUROC vs. 0.808 for "
        "end-to-end DenseNet-121 fine-tuning (+0.018, 95% CI 0.015–0.021, p < 0.001); better on all 14 findings.",
        "**VinDr-CXR, Vietnam (15,000 images, no retraining):** 0.906 ± 0.003 vs. 0.873 (+0.031, p < 0.001) — the "
        "advantage grows on external data.",
        "**Ensemble of two frozen encoders (RAD-DINO + CheXFound):** 0.834 on NIH and 0.915 on VinDr-CXR.",
        "**Interpretability:** each finding gets an attention map; the maps revealed a chest-drain shortcut for "
        "pneumothorax."]),
    ("h2", "A2. Problem and motivation"),
    ("bullets", [
        "**The usual recipe** (CheXNet and successors) fine-tunes an ImageNet CNN end-to-end. Every change of "
        "preprocessing, head or loss means training the whole network again.",
        "**One global vector:** the CNN ends in global average pooling, so the whole image becomes one vector. "
        "Small findings (a nodule, a small pneumothorax, a blunted costophrenic angle) are easily diluted.",
        "**Foundation models** such as RAD-DINO and CheXFound were pretrained on very many chest X-rays without "
        "labels. They can be used frozen, but most pipelines read only their global CLS token.",
        "**Our first version** (frozen RAD-DINO + MLP on the CLS token) reached 0.802 — significantly *below* "
        "fine-tuning (0.808, p = 0.002). Lung cropping did not close the gap. This motivated reading the patch "
        "tokens per finding."]),
    ("h2", "A3. Data"),
    ("table", ["Set", "Images", "Labels", "Used for"],
     [["NIH train", "78,235", "14, mined from reports (NLP)", "training heads / fine-tuning"],
      ["NIH validation", "8,289", "14, mined from reports", "early stopping, ensemble weight"],
      ["NIH test (official test_list.txt)", "25,596", "14, mined from reports", "final evaluation, used once"],
      ["VinDr-CXR (2 hospitals, Hanoi)", "15,000", "9, positive if ≥ 2 of 3 radiologists", "external test only"]],
     [2.0, 0.8, 1.9, 1.75]),
    ("bullets", [
        "NIH: 112,120 frontal images of 30,805 patients. Train and validation are split **by patient** (10% of "
        "patients for validation, seed 0), so no patient appears in two sets.",
        "VinDr-CXR shares 9 findings with NIH. For Nodule/Mass the model score is max(Nodule, Mass). Pneumonia, "
        "Edema, Emphysema and Hernia have no VinDr counterpart.",
        "NIH labels are noisy (extracted from report text); VinDr labels are cleaner (radiologists), which is why "
        "absolute AUROCs are higher on VinDr — compare models within a dataset, not across."]),
    ("h2", "A4. Method"),
    ("fig", "diagrams/fig1_overview_v2.png", 6.4, "Two-stage pipeline: Stage I frozen and run once, Stage II the "
            "only trained part."),
    ("numbered", [
        "**Stage I — token cache (frozen, once per dataset).** Image → resized to 518×518 → RAD-DINO (ViT-B/14) → "
        "CLS token (768-d) + 37×37 patch tokens → average-pooled to 8×8 = 64 patch tokens → stored as a 65×768 "
        "half-precision matrix per image.",
        "**Stage II — LQA head (trained).** LayerNorm → project patches 768→256 + position embedding (keys = "
        "values) → 14 learned queries cross-attend (8 heads) → Add & Norm → FFN (256→512→256) → one classifier per "
        "finding + linear skip from the CLS token → sigmoid → 14 probabilities.",
        "**Loss and training.** Binary cross-entropy over 14 findings; AdamW (lr 5×10⁻⁴, weight decay 0.05), "
        "cosine schedule, ≤ 30 epochs, batch 256, early stopping on validation mAUROC (patience 5), dropout 0.1, "
        "seeds 0, 1, 2.",
        "**Optional lung crop.** A PSPNet from TorchXRayVision segments the lungs; the box is enlarged by 8% and "
        "squared. We tested crop / full / full+crop and dropped the crop: it does not change RAD-DINO.",
        "**Baselines.** MLP on the CLS token; MLP on CLS + mean patch; other frozen encoders (ImageNet DenseNet, "
        "CheXpert DenseNet, BiomedCLIP); end-to-end DenseNet-121 fine-tuning (6.97 M parameters); the same heads "
        "on CheXFound (ViT-L/16)."]),
    ("fig", "diagrams/fig2_head_v2.png", 6.4, "The label-query attention head."),
    ("h2", "A5. Experiments — five research questions"),
    ("table", ["Question", "Experiment", "Answer"],
     [["RQ1 Accuracy", "LQA vs. fine-tuning and published results on NIH", "0.827 vs. 0.808; above all published "
       "CNNs on the official split, below EVA-X-B (0.835)"],
      ["RQ2 Generalisation", "Apply NIH-trained models to VinDr-CXR, no retraining", "0.906 vs. 0.873 (+0.031)"],
      ["RQ3 Robustness", "3 seeds; agreement between models", "seed std 0.001; models make different errors → "
       "ensembles +0.007"],
      ["RQ4 Ablation", "Head design, lung crop, encoder", "CLS 0.801 → +mean 0.815 → LQA 0.827; crop no effect; "
       "CheXFound also works (0.818)"],
      ["RQ5 Interpretability", "Attention maps of the 14 queries", "plausible regions; found a chest-drain "
       "shortcut"]],
     [1.3, 2.4, 2.75]),
    ("fig", "fig_results_v2.png", 6.4, "Main results: (a) NIH, (b) NIH vs. VinDr-CXR, (c) head ablation."),
    ("h2", "A6. Main results table (NIH test)"),
    ("table", ["Method", "Encoder", "mAUROC"],
     [["CheXpert DenseNet + MLP (full+crop)", "frozen", "0.711"],
      ["ImageNet DenseNet + MLP (crop)", "frozen", "0.747"],
      ["BiomedCLIP + MLP (full+crop)", "frozen", "0.756"],
      ["RAD-DINO + MLP, CLS (first version)", "frozen", "0.801–0.802"],
      ["DenseNet-121 fine-tuned (baseline)", "trained", "0.808"],
      ["RAD-DINO + MLP, CLS + mean patch", "frozen", "0.815"],
      ["CheXFound + LQA head", "frozen", "0.818 ± 0.001"],
      ["RAD-DINO + LQA head", "frozen", "0.827 ± 0.001"],
      ["Ensemble RAD-DINO LQA + fine-tune", "—", "0.834"],
      ["Ensemble RAD-DINO LQA + CheXFound LQA", "frozen", "0.834"]],
     [3.6, 1.2, 1.65], (7,)),
    ("h2", "A7. Contributions"),
    ("bullets", [
        "**Reusable token cache:** a frozen encoder is run once; every later experiment (new seed, head or label "
        "set) reads only the cache.",
        "**Label-query attention head:** one learned query per finding over the patch tokens, with a CLS skip path; "
        "0.76 M parameters and one attention map per finding.",
        "**Strict evaluation:** official split, patient-wise validation, 3 seeds, bootstrap CIs, paired bootstrap "
        "tests, external validation on VinDr-CXR, and a second encoder (CheXFound)."]),
    ("h2", "A8. How the project evolved"),
    ("table", ["Version", "What we did", "Outcome"],
     [["v1", "PSPNet lung crop; 4 frozen encoders × 3 views (full, crop, full+crop); linear/MLP heads on the CLS "
       "embedding; DenseNet-121 fine-tuning; VinDr-CXR external test", "best frozen 0.802 < fine-tune 0.808; crop "
       "helps only ImageNet features"],
      ["v2", "Token cache of RAD-DINO patch tokens; LQA head; 3 seeds; CheXFound tokens; ensembles; attention maps; "
       "paired tests on NIH and VinDr", "0.827 NIH, 0.906 VinDr — frozen now beats fine-tuning"],
      ["Deliverables", "Paper (YZU, arXiv, Overleaf), A0 poster, slides, GitHub repo, demo app", "—"]],
     [1.0, 3.6, 1.85]),
    ("h2", "A9. Limitations and future work"),
    ("bullets", [
        "NIH labels are noisy; VinDr covers 9 of 14 findings, and Atelectasis/Pneumothorax have < 70 positives.",
        "RAD-DINO and CheXFound saw NIH images (without labels) during pretraining — a possible domain advantage; "
        "no NIH labels were used by any encoder.",
        "Attention maps are coarse (8×8) and qualitative, not lesion segmentations.",
        "Fine-tuning used one seed; the LQA hyper-parameters were not tuned; CheXFound used only its last layer.",
        "Future: multi-layer tokens, finer grids, DeLong tests, calibration on the external site, evaluating the "
        "maps against VinDr bounding boxes."]),
    ("pagebreak",),

    # =============================================================================================
    ("h1", "Part B — Knowledge for the defense"),
    ("h2", "B1. Core concepts"),
    ("h3", "Task and data"),
    ("bullets", [
        "**Multi-label classification:** an image can have several findings at once (or none). Each finding is a "
        "separate yes/no problem → one sigmoid per finding, not a softmax over findings.",
        "**Patient-wise split:** images of one patient go to only one set; otherwise the model could recognise the "
        "patient instead of the disease (data leakage).",
        "**Label noise:** NIH labels were mined from radiology reports by NLP, so some are wrong or missing.",
        "**External validation / domain shift:** testing on data from other hospitals, scanners and populations "
        "(VinDr-CXR) shows whether the model generalises."]),
    ("h3", "Models"),
    ("bullets", [
        "**CNN / DenseNet-121:** convolutional network with dense connections; ends with global average pooling. "
        "Our fine-tuning baseline (6.97 M parameters, 224×224 input).",
        "**Fine-tuning vs. frozen:** fine-tuning updates all weights for the task; frozen keeps the encoder fixed "
        "and trains only a head. **Linear probing** = frozen encoder + linear classifier on the global embedding.",
        "**Vision Transformer (ViT):** splits the image into patches (14×14 px for RAD-DINO), turns each into a "
        "**token** (vector), and processes all tokens with self-attention. A special **CLS token** summarises the "
        "whole image.",
        "**Self-supervised learning / DINO / DINOv2:** learns features without labels by *self-distillation*: a "
        "student network must match a teacher's output on different crops/views of the same image. Side effect: "
        "the CLS token becomes almost invariant to cropping — this explains why lung cropping did not help "
        "RAD-DINO (cosine 0.994).",
        "**Foundation model:** a large model pretrained on broad data and reused for many tasks. **RAD-DINO** "
        "(Microsoft): DINOv2 ViT-B/14 trained on chest X-rays from five public datasets. **CheXFound:** ViT-L/16 "
        "at 512 px, larger. **BiomedCLIP:** image–text model trained on PubMed figures."]),
    ("h3", "Attention and the head"),
    ("bullets", [
        "**Query, Key, Value:** the query asks *what am I looking for*, keys say *what each position contains*, "
        "values are *what is taken*. Attention weight = similarity(query, key), normalised by softmax.",
        "**Self-attention vs. cross-attention:** self-attention mixes tokens of one sequence; **cross-attention** "
        "lets one set (our 14 label queries) read another set (the 64 patch tokens).",
        "**Label queries:** idea from DETR / Query2Label / ML-Decoder — a fixed set of learned vectors, each "
        "specialising in one output (here one finding).",
        "**Multi-head attention:** 8 heads of width 32 look at the patches in different ways; their outputs are "
        "concatenated.",
        "**LayerNorm, residual, FFN, GELU, dropout:** standard transformer parts — normalisation, skip connection "
        "for stable training, a small per-token MLP, a smooth activation, and random zeroing for regularisation.",
        "**CLS skip path:** a linear layer from the CLS token directly to the 14 logits, giving a global estimate "
        "that the queries refine."]),
    ("h3", "Training and evaluation"),
    ("bullets", [
        "**Binary cross-entropy (BCE):** standard loss for independent yes/no outputs.",
        "**AdamW:** Adam with decoupled weight decay. **Cosine schedule:** learning rate decreases along a cosine "
        "curve. **Early stopping:** keep the epoch with the best validation mAUROC; stop after 5 epochs without "
        "improvement.",
        "**Seed:** random initialisation and data order; we train 3 seeds and report mean ± std.",
        "**ROC curve / AUROC:** plots true-positive rate vs. false-positive rate over all thresholds; the area is "
        "the probability that a random positive is scored above a random negative. Threshold-free and suitable for "
        "imbalanced data. **mAUROC:** unweighted mean over findings.",
        "**Bootstrap CI:** resample the test images with replacement 1,000 times, recompute the metric, take the "
        "2.5–97.5 percentiles. **Paired bootstrap:** both models on the same resample → difference → p-value.",
        "**Ensemble:** weighted average of two models' probabilities; the weight is chosen on validation.",
        "**Shortcut learning:** the model uses a spurious cue (e.g. a chest drain placed to treat pneumothorax) "
        "instead of the disease itself.",
        "**Spearman correlation:** correlation of rankings; we use it to measure how similarly two models rank the "
        "test images."]),

    ("h2", "B2. The equations, one by one"),
    ("p", "**(1) Token cache** — one image becomes 65 vectors: the CLS token and 64 pooled patch tokens."),
    ("eq", r"\mathbf{T} = \left[\mathbf{c};\, \bar{\mathbf{P}}_{1,1};\, \dots;\, \bar{\mathbf{P}}_{8,8}\right] "
           r"\in \mathbb{R}^{65 \times 768}"),
    ("p", "37×37 patch tokens are averaged into an 8×8 grid; each pooled token covers 1/64 of the image. The grid "
          "keeps heart, hila, apices and costophrenic angles in different tokens."),
    ("p", "**(2) Keys and values** — LayerNorm, project 768→256, add learned position embeddings."),
    ("eq", r"\mathbf{K} = \mathbf{V} = \tilde{\mathbf{P}}\mathbf{W}_p + \mathbf{b}_p + \mathbf{E}_h"),
    ("p", "**(3) Attention weights** — how strongly each finding looks at each of the 64 regions."),
    ("eq", r"\mathbf{A}_h = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{W}_h^{Q}\left(\mathbf{K}\mathbf{W}_h^{K}"
           r"\right)^{\top}}{\sqrt{d_k}}\right)"),
    ("bullets", [
        "Q (14×256) are learned parameters — one query per finding, not computed from the image.",
        "Dividing by √dₖ (dₖ = 32) keeps the dot products from growing with the dimension; otherwise softmax "
        "saturates and gradients vanish.",
        "Each row of A (14×64) sums to 1. Averaged over 8 heads and reshaped to 8×8 it is the attention map."]),
    ("p", "**(4) Gather the evidence** — weighted average of the values, heads concatenated and mixed."),
    ("eq", r"\mathbf{O} = \left[\mathbf{A}_1\mathbf{V}\mathbf{W}_1^{V};\, \dots;\, \mathbf{A}_H\mathbf{V}"
           r"\mathbf{W}_H^{V}\right]\mathbf{W}^{O}"),
    ("p", "If every weight were 1/64 this would be plain mean pooling — so the LQA head **generalises** the "
          "“CLS + mean patch” baseline. The ablation shows +0.014 for mean pooling and another +0.011 for "
          "per-finding attention."),
    ("p", "**(5) Add & Norm and feed-forward** — residual connection, normalisation, small MLP per finding."),
    ("eq", r"\mathbf{H} = \mathrm{LN}(\mathbf{Q} + \mathbf{O}), \quad \mathbf{H}' = \mathbf{H} + "
           r"\mathrm{FFN}(\mathbf{H})"),
    ("p", "**(6) Score of finding c** — its own classifier plus the global CLS estimate; sigmoid gives the "
          "probability."),
    ("eq", r"s_c = \mathbf{w}_c^{\top}\mathbf{h}'_c + b_c + \left(\mathbf{W}_s\tilde{\mathbf{c}} + "
           r"\mathbf{b}_s\right)_c, \quad p_c = \sigma(s_c)"),
    ("p", "**(7) Binary cross-entropy** — 14 independent yes/no problems, averaged over images and findings."),
    ("eq", r"\mathcal{L} = -\frac{1}{NC}\sum_{i,c}\left[y_{ic}\log p_{ic} + (1-y_{ic})\log(1-p_{ic})\right]"),
    ("p", "No class weighting: AUROC depends only on the ranking of scores. Model selection uses validation "
          "mAUROC, not the loss."),
    ("p", "**(8) AUROC** — fraction of (positive, negative) pairs ranked correctly; 0.5 = random, 1 = perfect."),
    ("eq", r"\mathrm{AUROC}_c = \frac{1}{n_c^{+} n_c^{-}}\sum_{i,j}\mathrm{I}\left[p_{ic} > p_{jc}\right]"),
    ("p", "**(9) Paired bootstrap p-value** — on 1,000 shared resamples compute Δ = m_A − m_B; two-sided test."),
    ("eq", r"p = 2\min\left(\hat{P}\left[\Delta^{(b)} \leq 0\right],\, \hat{P}\left[\Delta^{(b)} \geq 0\right]"
           r"\right)"),
    ("p", "*Paired* matters: both models are scored on the same images, so shared noise cancels and the "
          "comparison is more precise than comparing two separate CIs."),

    ("h2", "B3. Numbers to remember"),
    ("table", ["Item", "Value"],
     [["NIH images / patients / findings", "112,120 / 30,805 / 14"],
      ["Split (train / val / test)", "78,235 / 8,289 / 25,596 (official)"],
      ["VinDr-CXR", "15,000 images, 9 shared findings, ≥ 2 of 3 radiologists"],
      ["RAD-DINO", "ViT-B/14, 518 px, D = 768, 37×37 patches → 8×8"],
      ["LQA head", "759,324 parameters (14 queries = 3,584); d = 256, 8 heads, FFN 512, dropout 0.1"],
      ["NIH result", "0.827 ± 0.001 (seeds: 0.826 / 0.828 / 0.828) vs. fine-tune 0.808"],
      ["Difference vs. fine-tune", "+0.018 (95% CI 0.015–0.021), p < 0.001, 14/14 findings"],
      ["VinDr result", "0.906 ± 0.003 vs. 0.873 (+0.031, CI 0.024–0.039)"],
      ["NIH-9 (same 9 findings)", "0.813 vs. 0.794"],
      ["Ablation", "CLS 0.801 → CLS + mean 0.815 → LQA 0.827"],
      ["Lung crop on RAD-DINO", "−0.000 (p = 0.44); cosine full vs. crop 0.994"],
      ["CheXFound", "MLP CLS 0.790, + mean 0.803, LQA 0.818 ± 0.001; VinDr 0.890"],
      ["Ensembles", "0.834 NIH; 0.914–0.915 VinDr"],
      ["Largest per-finding gains (NIH)", "Emphysema 0.941 vs 0.898; Pneumothorax 0.889 vs 0.849"],
      ["Published (official split)", "Wang 0.745 · Guendel 0.807 · SDFN 0.815 · DualCheXNet 0.823 · EVA-X-B 0.835"]],
     [2.4, 4.05]),

    ("h2", "B4. Likely questions and model answers"),
    ("qa", [
        ("The encoder is someone else's model — what is your contribution?",
         "Using pretrained encoders is standard (everyone uses ImageNet weights). Our contribution is how the "
         "features are read (the label-query head), the cached two-stage pipeline, and the strict evaluation. With "
         "the same frozen encoder, a CLS-token head gives 0.801 (worse than fine-tuning); our head gives 0.827 "
         "(better)."),
        ("Why keep the encoder frozen instead of fine-tuning RAD-DINO?",
         ["Every experiment reuses the same features, so heads are compared cleanly.",
          "Only 0.76 M parameters are fitted to NIH, so the model overfits less to NIH's noisy labels — the "
          "advantage grows on VinDr (+0.031 vs. +0.018).",
          "Fine-tuning RAD-DINO is a natural next step, not in this scope."]),
        ("Why one query per finding?",
         "Different findings live in different regions: the heart for Cardiomegaly, the costophrenic angles for "
         "Effusion, the lung periphery for Pneumothorax. One global vector cannot favour the right region for all 14 "
         "at once. The attention maps show the queries do look at different places."),
        ("What does the CLS skip path do?",
         "It adds a global estimate from the CLS token, which helps findings that depend on the whole thorax and "
         "stabilises training; the queries add localised evidence on top."),
        ("Why 8×8 pooling?",
         "It keeps the main anatomical regions in separate tokens while keeping the cache compact. Finer grids are "
         "future work."),
        ("Why sigmoid and BCE, not softmax?",
         "The task is multi-label: an image can have several findings. Softmax would force them to compete."),
        ("Why no class weights or focal loss despite imbalance?",
         "AUROC depends only on the ranking of scores, so re-weighting does not change what is measured; model "
         "selection uses validation mAUROC. Focal loss could be tried as future work."),
        ("Why AUROC and not accuracy?",
         "Strong imbalance (Hernia has 227 positives in 112k images): accuracy would be high for a model that "
         "always says “no”. AUROC is threshold-free and is the standard metric of this benchmark."),
        ("Is +0.018 significant?",
         "Yes: paired bootstrap p < 0.001, the 95% CI (0.015–0.021) excludes 0, the seed std is 0.001, and the head "
         "is better on all 14 findings."),
        ("Is there data leakage?",
         "No encoder used NIH labels; the test set is used once; all choices were made on validation; the split is "
         "by patient. RAD-DINO and CheXFound saw NIH images without labels during pretraining — stated as a "
         "limitation; the VinDr results support that the gain is not only familiarity with NIH."),
        ("Why are AUROCs higher on VinDr than on NIH?",
         "VinDr labels come from radiologists (≥ 2 of 3 agree) and are cleaner than NIH's report-mined labels. "
         "Compare models within a dataset, not absolute values across datasets."),
        ("Why crop and full image? Why did you drop the crop?",
         "We tested full, crop and full+crop. For RAD-DINO the difference is zero (p = 0.44; full+crop +0.001, "
         "p = 0.50) because its embeddings of the full image and the crop are almost identical (cosine 0.994). "
         "Cropping helps only ImageNet features. So the final pipeline uses full images."),
        ("Why is CheXFound, a larger model, worse than RAD-DINO here?",
         "Only inside our pipeline: we used CheXFound's last layer only (its own head uses four), and pooling 32×32 → "
         "8×8 compresses it more. It still beats fine-tuning (+0.010), which shows the head is not tied to one "
         "encoder."),
        ("Are the attention maps a segmentation?",
         "No. They are coarse (8×8), averaged over heads, and qualitative: they show where the head pooled features, "
         "not the lesion outline. They are useful for finding shortcuts such as chest drains."),
        ("Is this state of the art?",
         "We do not claim it. EVA-X-B fine-tuned reaches 0.835. Our point is reaching the level of fine-tuned "
         "foundation models without fine-tuning the encoder."),
        ("Why do ensembles help?",
         "The models rank images differently (Spearman 0.71 between LQA and fine-tuning), so their errors are "
         "partly independent and averaging cancels some of them (+0.007)."),
        ("How did you choose the hyper-parameters?",
         "The LQA settings were fixed before the first run and not tuned; early stopping and the ensemble weight "
         "use only the validation set."),
        ("What would you do next?",
         "Multi-layer tokens, finer grids, fine-tuning the encoder, DeLong tests, calibration on VinDr, and checking "
         "the attention maps against VinDr bounding boxes."),
    ]),

    ("h2", "B5. Where things are in the code"),
    ("table", ["What", "Where"],
     [["Data loading, patient-wise split", "src/cxr_api.py: load_nih, load_vindr, nih_to_vindr_scores"],
      ["Lung crop", "src/cxr_api.py: LungCropper (PSPNet, margin 8%, fallback 15%)"],
      ["Encoders", "src/cxr_api.py: RadDino, CheXFound, BiomedCLIP, XRVDenseNet, TorchvisionDenseNet"],
      ["Token cache", "src/cxr_api.py: extract_tokens, load_token_cache"],
      ["LQA head + training", "src/cxr_api.py: AttnHead, train_attn_head"],
      ["MLP / linear heads", "src/cxr_api.py: Head, train_head"],
      ["Fine-tuning baseline", "src/cxr_api.py: finetune_densenet"],
      ["Metrics, tests", "src/cxr_api.py: evaluate, paired_bootstrap, rowwise_cosine"],
      ["Notebooks (generated by build_notebooks.py)", "01 crop · 02a–d embeddings · 03 heads · 04a/b fine-tune · "
       "07 VinDr · 10 RAD-DINO tokens · 11 LQA head · 12 seeds + VinDr · 13 CheXFound tokens · 14 comparison"],
      ["Paper, poster, figures", "report/build_paper_yzu.py, build_paper_arxiv.py, build_poster_yzu.py, "
       "make_figures_arxiv.py"]],
     [2.2, 4.25]),

    ("h2", "B6. Short pitches to practise"),
    ("box", "30-second pitch", "Fine-tuning a whole CNN reduces each X-ray to one vector and must be repeated for "
            "every experiment. We freeze a chest-X-ray foundation model, cache its patch tokens once, and train a "
            "small head in which each of the 14 findings has its own query that looks for evidence in the image. "
            "It beats fine-tuning on NIH (0.827 vs 0.808) and even more on Vietnamese hospital data (0.906 vs "
            "0.873), and shows where each finding was detected."),
    ("box", "How to walk through Figure 2 (the head)", [
        "Start left: 64 cached patch tokens → projected to keys/values (Eq. 2).",
        "Middle: 14 label queries attend to them (Eq. 3–4) — point at the 14×64 attention matrix.",
        "Right: Add & Norm, FFN (Eq. 5), per-finding classifier + CLS skip, sigmoid (Eq. 6).",
        "Bottom: real attention maps — each finding looks at a different region."]),
]
