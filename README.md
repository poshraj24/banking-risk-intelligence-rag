This project builds a Banking Risk Intelligence and Policy RAG Portal. 
It analyzes transaction/customer data, detects potential fraud or risk, 
visualizes business patterns, and provides an AI assistant for explaining 
banking policies and model outputs.

Brief Summary:
Notebook 01_dataset_understanding.ipynb turns raw data into decisions: we pinned the 3.5% fraud rate / ~28:1 imbalance (so accuracy is useless, AUC/PR-AUC is the metric), quantified the block-structured missingness, grouped the features (C/D/M/V/card/addr/id_), found the extreme skew (TransactionAmt skew ~14, 278 cols with |skew|>5 → log1p), confirmed a 6-month span (→ temporal split, not random), and showed identity presence carries ~4× the fraud rate. Decision-oriented EDA, which is the point of EDA.

Notebook 02_dataset_cleaning.ipynb executes that plan in the right order: key-integrity asserts first, MNAR-aware missingness with _isnan flags, NZV + dead-column pruning, feature engineering (time, cyclic, has_identity, card1 aggregates), cardinality-based encoding split into a tree branch (label + frequency, NaNs kept) and a linear branch (one-hot + median-impute + log1p), then a time-based 80/20 split built last, with a leakage assertion and metadata persisted. The tree/linear split is a smart touch — most people force one representation.