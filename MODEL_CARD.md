# 📑 Model Card: Isolation Forest AML Detector (v1.0.0)

## 🎯 1. Intended Use: 
* Primary objective: Unsupervised detection of financial anomalies and money laundering (AML) patterns in real time on transaction streams. 
* Operational functionality: The model is exposed via a containerized FastAPI. It intercepts each incoming transaction, cross-references its data on the fly with a topological graph database, calculates an anomaly score, and generates local explainability (XAI) signals in the event of an alert. 
* Target Users: Banking compliance teams, fraud analysts, and AML (Anti-Money Laundering) investigators.
## 📊 2. Data (Training Data) 
* Data source: PaySim synthetic reference dataset, simulating real mobile financial flows derived from original accounting logs. 
* Temporal Split Strategy: Train Set (Reference): Days 1 through 25 (Step 1-594) used for unsupervised learning of “standard” behavior. 
Test Set (Masked Production): Days 26 through 30 (Step >594) used for final performance validation. * Feature Engineering (Zero-Leakage): Business variables were calculated using historical cumulative counters that carry the state from the past into the future, ensuring the complete absence of data leakage (look-ahead bias). 
* Key discriminating variables: 
==>Business variables: amount, sender_balance_diff, receiver_balance_diff, balance_ratio. 

==>Graph topological variables (Louvain / PageRank): nw_pagerank, nw_clustering, nw_community. 

==>Temporal variables: Cyclical profiles of hours and days.

## 🏆 3. Performance (Evaluation Results)
The model was configured with a strict contamination threshold of 3.0% following a grid search. The final performance results, validated on the held-out test set (Days 26–30), are as follows:


| Metric | Score (Fraud class) | Operational Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **95,0 %** | Overall accuracy rate of the system on the network. |
| **Recall** | **65,0 %** | 65% of actual fraud cases are detected (a major improvement over the initial model, which lacked business-specific features and had a detection rate capped at 2.0%). |
| **Precision** | **61,0 %** | 65 out of every 10 alerts generated are confirmed cases of fraud. This ratio drastically reduces alert fatigue for compliance teams. |
| **F1-Score** | **0,63** | Optimal inflection point confirming the mathematical robustness of the model. |

*Methodological Note: The model underwent rigorous validation to confirm its conceptual soundness, operational robustness, and stability across the population.

## ⚠️ 4. Limitations & Risks (Limitations & Bias)
 * End-of-Month Seasonality (Data Drift): The model is highly sensitive to users’ account management habits during payroll and month-end closing periods. Drift analysis with Evidently AI shows that the drastic increase in accounts emptied 100% (balance_ratio at 1.0) at the end of the month mechanically shifts the model’s predictions to the left (Anomaly). 
 * Risk of False Positives: The model may trigger false alerts on legitimate but structurally extreme behaviors (e.g., a long-standing customer making an unusually large savings transfer to close an account). 
 * New Users with No History (Cold Start): For a completely new account appearing in the system in real time, the network topological variables and cumulative frequencies have no historical data. The model defaults to safe values (0.0), which may locally affect the alert’s accuracy. 
 * Mitigation Strategy: It is recommended to implement dynamic alert thresholds during the last 5 days of the month or to schedule an automated monthly retraining via Prefect to account for this natural seasonal drift.