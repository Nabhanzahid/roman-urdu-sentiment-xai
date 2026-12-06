# Local Explainability for Fine-Grained Sentiment Classification in Roman Urdu Social Media Text

An end-to-end NLP and Explainable AI (XAI) benchmarking framework evaluating **LIME**, **SHAP**, and **Integrated Gradients** on fine-tuned multilingual transformers (**mBERT** and **XLM-RoBERTa**) for 3-class Roman Urdu sentiment analysis (`Negative`, `Neutral`, `Positive`).

## Research Questions
1. **RQ1 (Faithfulness):** How faithful are token-level attributions under ERASER perturbation metrics (*Comprehensiveness* and *Sufficiency*)?
2. **RQ2 (Orthographic Stability):** How stable are explanations under common Roman Urdu spelling variations (e.g., `acha` $\rightarrow$ `achha`, `bht` $\rightarrow$ `bohat`, `nhi` $\rightarrow$ `nahi`)?
3. **RQ3 (Code-Switching Impact):** Does Urdu–English code-switching improve or degrade explanation faithfulness and stability?
4. **RQ4 (Human Rationale Alignment):** How closely do top-$k$ XAI rationales align with human-annotated sentiment keywords?

## Repository Structure
- `NLP_Project_Roman_Urdu_Sentiment_XAI.ipynb` — Main pipeline on the UCI Roman Urdu Dataset (`mBERT`, `XLM-R`, `TF-IDF + LR`, LIME/SHAP/IG, and RQ1–RQ4 benchmarks).
- `Roman_Urdu_XAI_MultiDataset_Benchmark.ipynb` — Cross-dataset generalization benchmark across `Aimlab/Sentiment-Analysis-Roman-Urdu` and `Khubaib01/RomanUrdu-NLP-Sentiment-Corpus`.
- `model_comparison.csv` — Classification accuracy and Macro-F1 across baseline and transformer models.
- `summary_rq1_rq2.csv` — Faithfulness (*Comprehensiveness*, *Sufficiency*) and spelling stability (*Spearman's $\rho$*, *Top-$k$ Jaccard*) results.
- `summary_rq3_codeswitch.csv` — Performance breakdown between pure Roman Urdu and code-switched social media text.
- `summary_rq4_human_agreement.csv` & `human_annotation_subset_annotated.csv` — Human word-level rationale overlap evaluation ($N=150$).

## Key Findings (UCI Roman Urdu Benchmark)
- **SHAP** achieves the highest orthographic spelling stability (**0.9185 Spearman $\rho$** on mBERT; **0.8599** on XLM-R) and highest human rationale alignment (**0.3273 Top-3 Jaccard** on XLM-R).
- **LIME** yields the highest Comprehensiveness (**0.2516** on XLM-R), while **Integrated Gradients** exhibits the highest sensitivity to Roman Urdu spelling noise.
- **Code-switched** sentences consistently exhibit higher Comprehensiveness and Top-$k$ stability than pure Roman Urdu text across perturbation-based explainers.
