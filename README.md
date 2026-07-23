📊 Graph-Based Anomaly Detection & Risk Platform

# 1. Quick Start & Executionbash
```
# 1. Clone and navigate
git clone https://github.com/ngahyves/Graph-Based-Anomaly-Detection-Platform.git
cd Graph-Based-Anomaly-Detection-Platform

# 2. Setup and isolate runtime
python -m venv aml_env
source aml_env/bin/activate  # On Windows: aml_env\Scripts\activate

# 3. Install production dependencies and start servers
pip install -r requirements.txt
prefect server start

# 4. Spin up the entire multi-container infrastructure stack
docker-compose up --build

```
# 2. Platform Architecture & Core Components
```

   [Raw Transaction API Ingestion] 
                 │
                 ▼
     ┌───────────────────────┐
     │  FastAPI Ingress Layer│
     └───────────┬───────────┘
                 │
                 ▼
   ===================================
   [ 1. DATA VALIDATION & SANITY LVR ] ──► (Block invalid types,
   [     Via Pandera & Pydantic      ]     invalid types, etc.)
   ===================================
                 │
                 ▼
    [2. IN-MEMORY FEATURE STORE] ◄──(Lookup ID: nameOrig / nameDest)
    (Instant PageRank, Louvain, Betweenness)
                 │
                 ▼
[3. FEATURE FUSION: TABULAR + GRAPH]
                 │
                 ▼
   ===================================
   [ 4. MODEL VALIDATION FRAMEWORK   ] ──► (Verify stability via Spearma,
   [   Conceptual Soundness & XAI    ]     Bootstrap and fraud profiles)
   ===================================
                 │
                 ▼
[5. INFERENCE: OPTIMIZED ISOLATION FOREST] ──► [Risk Score / Alert Generation]

```

## 🛠️ Components description

Data Validation & Sanity Layer (Pandera & Pydantic): Secures the pipeline's input. It intercepts transactions at the API level to immediately block corrupted or out-of-bounds data before any transformation takes place.

In-Memory Feature Store (network.lookup): Compiles and exports NetworkX topologies. Performs key-value lookups in microseconds on `nameOrig` and `nameDest` to instantly enrich the transaction with graph metrics without having to recalculate the network during inference.

Model Validation Framework (Quality Assurance & Stability): An automated software layer that evaluates the model’s mathematical robustness (boundary tests, noise resilience via bootstrapping, and Spearman’s correlation calculation) before validating its deployment.

Orchestration & Tracking (Prefect & MLflow): Prefect manages the continuous data pipeline and retraining cycles. MLflow centralizes and versions stability metrics, artifacts, and validation reports.

# 3. Detailed Model Validation & Soundness Framework

To meet banking compliance and auditability requirements, the Model Validation Framework automatically runs and logs the following checks in MLflow:

## A. Conceptual Soundness & Data Sanity (Solidité Conceptuelle)

Bounds Checks: Verifies the mathematical consistency of transformations (e.g., ensuring that balance ratios remain strictly between 0 and 1, and that cyclic time encodings fall within the interval \([-1, 1]\)).

Empirical boundary analysis: Automatically generates a map of anomaly scores (distribution) to visually validate that the Isolation Forest separates transactions according to a financially consistent logic.

Positive Scores (> 0): Represent normal data. The higher the score (around 0.10–0.12), the more “confident” the model is that the transaction is routine.
Negative Scores (< 0): Represent anomalies. The lower the score (around -0.15, -0.20), the more the model considers the transaction to be suspicious and isolates it.

![alt text](reports/validation/anomaly_scores_distribution.png)

## B. Robustness & Stability 

Seed Sensitivity: Retrains the model with different `random_state` values and calculates a Spearman rank correlation between the old and new scores. We had a correlation score of 0.9863 where a correlation close to 1.0 ensures that the priority of the generated alerts does not depend on the randomness of the initialization.

Robustness tests show that the Forest Isolation model is generally stable:
the scores remain strongly correlated when the random_state changes,
the anomaly rate varies consistently with the contamination parameter,
the subsamples produce similar results,
and the most pronounced anomalies are consistently detected.
The model exhibits satisfactory robustness for use in anomaly detection.

Robustness tests show that the Forest Isolation model is highly stable.
The averages of the anomaly scores across different subsamples exhibit extremely low variance (≈ 5×10⁻⁷), indicating that the model maintains consistent behavior even when the training data is slightly modified.
This stability is a strong indicator of conceptual and operational robustness.

## C. Model Explainability (Explicabilité & Audit)

Feature profiling: Automatically calculates the averages of business variables for the “Normal” vs. “Anomaly” groups, generating a clear descriptive signature of the detected fraud (e.g., average balance deviation).

Importance via Unsupervised Permutation: Uses a pseudo-target mechanism (the model’s predictions serve as the target) to randomly shuffle each variable and scientifically quantify the weight of graph features in the final decision.
![alt text](reports/validation/permutation_importance.png)

# 4. Experimental Results & Benchmarking.

## A. Anomaly Detection & Clustering Performance

Unsupervised Detection Protocol
The experiment conducted on the anomaly detection model (Isolation Forest) validated a rigorous and iterative approach, structured around three scientific pillars:

1. The Challenge of Dimensionality Demonstrated
Initial training on all 32 variables resulted in operational failure (recall stuck at 3.4%). Importance Permutation revealed a major interaction bias in unsupervised mode: noise variables masked the signal from key features, forcing the algorithm to isolate non-fraudulent micro-anomalies.

2. The Power of Domain Knowledge
By replacing automated selection with targeted filtering based on 10 key variables for financial fraud (Amounts, Balance Discrepancies, Account Profiles, and Time Cycles), the mathematical space was streamlined. This reduction in dimensionality unlocked the discriminatory power of Isolation Forest.

3. Arbitrage and Operational Sensitivity
The sensitivity analysis of the contamination rate reveals the perfect theoretical trade-off curve:

The Statistical Sweet Spot: The Economic & AML Choice: In a real-world banking compliance scenario, the optimal choice is a rate of 3.0%. This setting captures 70.3% on tarin set and 65% of the total fraudulent volume (recall), accepting a precision of 60%. 

Due to the extreme class imbalance, the hyperparameter tuning placed a strong emphasis on recall 

![alt text](reports/image.png)

Model selection: Isolation Forest was selected for production due to its excellent balance between computational efficiency and recall.

Clustering: K-Means failed due to its rigid spherical assumptions. HDBSCAN successfully isolated high-risk atypical clusters without defining a k parameter in advance.
K-Means produces clean clusters according to standard metrics, but does not reveal any fraudulent structures.
HDBSCAN, despite low Silhouette and Davies–Bouldin scores, clearly identifies a cluster of anomalies (-1) and a suspicious cluster (1) with a high concentration of fraud.
For fraud detection, HDBSCAN is significantly superior to K-Means.
The metrics best suited for HDBSCAN are cluster stability, membership probabilities, and fraud concentration per cluster.

## B. Topological Graph Analysis (NetworkX & Louvain)

Methodology: Modeling transactions as graphs, calculating centrality measures (degree, betweenness), and detecting communities using the Louvain algorithm.

![alt text](reports/image-1.png)

### PageRank Distribution (Influence & Importance)

* Concept: PageRank measures an account’s influence within the network. A high score indicates that the account receives funds from sources that are themselves active or significant.
* Observation: There is a sharp, vertical drop. Nearly all nodes have a score close to zero. The maximum score remains extremely low.
* Interpretation: The network does not feature any “master nodes” or financial centers of gravity. In PaySim, accounts are often short-lived. This metric confirms the absence of complex accumulation structures associated with large-scale money laundering (Grand Corruption). The few variations on the right are statistical noise rather than strategic hubs.

 ### In-Degree Distribution (Popularity & Reception)
* Concept: The in-degree represents the total number of transactions received by a single account.
Observation: The curve decreases steadily but very steeply. The vast majority of accounts receive exactly one transaction, and a tiny minority receive two or three.

* Interpretation: Unlike a real banking network where “collector” accounts (e.g., merchants, centralizing accounts) receive thousands of transfers, PaySim primarily simulates one-to-one relationships. This “isolated star” topology limits the detection of money mule accounts based solely on the volume of relationships, making the anomaly more behavioral (amount/time) than structural.

### Betweenness Centrality (Intermediary Roles & Bridges)

* Concept: Betweenness centrality measures how often an account appears on the shortest path between two other accounts. It identifies “mandatory nodes” or money laundering intermediaries.
Observation: The score is 0 for virtually the entire network.
* Interpretation: This is the most significant result. A zero intermediary score proves the absence of transaction chains. The dataset does not simulate the “layering” (dispersion) stage of money laundering, where money passes through multiple accounts to conceal its origin. Transactions are atomic and disconnected from one another.

### Louvain Community Detection (Cluster Analysis)
* Concept: The Louvain algorithm seeks to partition the network into “communities” (groups of accounts that interact intensively with one another but rarely with the outside world).

* Observation: The algorithm identified 763,418 distinct communities among approximately 2 million nodes. The “largest” criminal communities contain only 2 cases of fraud.

* Interpretation:

==> Network fragmentation: With an average of 2.6 individuals per group, the PaySim network is extremely fragmented. There is no financial “social fabric.”
==> Cell structure: The limit of 2 fraud cases per community confirms PaySim’s fraud model: an isolated binary relationship between a victim and a destination account.
==> Utility for the pipeline: Although the communities are small, the nw_community identifier remains a powerful feature. It allows each transaction to be labeled as belonging to a “micro-cell.” If a community is identified as fraudulent, all members of that cell can be flagged for priority investigation.

# 5. 🛡️ Drift Analysis & Production Monitoring

Fraudsters’ behavior changes dynamically (Concept Drift). The platform incorporates automated Evidently AI monitors:

* 1st Report (data_drift_report.html): Compares the distributions of variables between the reference period (Days 1–25) and the production period (Days 26–30).
![alt text](image.png)

* 2nd Report (prediction_drift_report.html): Monitors shifts in the decision function (decision_function) for anomaly scores in real time.
![alt text](image-1.png)

## 💡 Production Insight : 

Our monitoring detected a statistically significant data drift at the end of the month (Days 26–30). In-depth analysis has shown that this reflects macroeconomic seasonality (payday, recurring bills). The system triggers automatic retraining or adjusts alert thresholds via Prefect to prevent a surge in false alerts during month-end closings.

# 6. 🔌 Production Deployment & API Exposure

* Primary Endpoint: POST /predict
* Logic: Receives the transaction, applies schema validation (Pandera/Pydantic), queries the in-memory feature store, merges the data, performs robustness framework validation, and immediately returns the risk vector.

## Technical Stack Summary
* Core :Python, Scikit-Learn, NetworkX, HDBSCAN
* MLOps & Orchestration : Prefect, MLflow, Docker, Docker Compose
* Data Quality & Monitoring : Pandera, Pydantic, Evidently AI
* Deployment : FastAPI