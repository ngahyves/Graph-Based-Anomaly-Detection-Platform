"""
src/models/network_analysis.py
Description: Production-ready Object-Oriented pipeline for AML Network Feature Engineering.
"""

import os
import gc
import pickle
import yaml
import pandas as pd
import networkx as nx
from community import community_louvain
from config.logging import get_logger

logger = get_logger(__name__)


class NetworkAnalyzer:
    """Class to build transaction graphs, extract centralities, and detect community structures for AML."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        self.seed = self.config["network"]["seed"]
        self.G = None
        self.X_train = None

    def _load_config(self) -> dict:
        """Loads configuration file safely."""
        if not os.path.exists(self.config_path):
            logger.error(f"Configuration file '{self.config_path}' not found.")
            raise FileNotFoundError(f"Missing configuration at {self.config_path}")
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def load_data_and_build_graph(self):
        """Loads the preprocessed parquet and instantiates the directed graph."""
        train_path = self.config['paths']['train_processed_data']
        logger.info(f"Loading preprocessed train data from: {train_path}")
        self.X_train = pd.read_parquet(train_path)

        logger.info("Building directed graph from transaction IDs (Vectorized)...")
        self.G = nx.from_pandas_edgelist(
            self.X_train,
            source='sender_id',
            target='recipient_id',
            create_using=nx.DiGraph()
        )
        logger.info(f"Graph built successfully: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges.")

    def compute_centralities(self):
        """Computes and maps topological centralities dynamically based on config setup."""
        if self.G is None:
            raise ValueError("Graph not initialized. Call load_data_and_build_graph() first.")

        centrality_algos = self.config["network"]["algorithms"]["centrality"]
        logger.info("\n--- 1. RUNNING CENTRALITY ENGINEERING LAYER ---")

        # PageRank
        if "pagerank" in centrality_algos:
            logger.info("Computing PageRank scores...")
            pagerank_scores = nx.pagerank(self.G, alpha=0.85)
            self.X_train['nw_pagerank'] = self.X_train['sender_id'].map(pagerank_scores).fillna(0).astype('float32')
            del pagerank_scores

        # In-Degree
        if "degree" in centrality_algos:
            logger.info("Computing In-Degree Centrality...")
            indegree_scores = nx.in_degree_centrality(self.G)
            self.X_train['nw_indegree'] = self.X_train['recipient_id'].map(indegree_scores).fillna(0).astype('float32')
            del indegree_scores

        # Betweenness (Sampled)
        if "betweenness" in centrality_algos:
            k_nodes = min(50, self.G.number_of_nodes())
            logger.info(f"Estimating Betweenness Centrality (sampling k={k_nodes} nodes)...")
            betweenness_scores = nx.betweenness_centrality(self.G, k=k_nodes, seed=self.seed)
            self.X_train['nw_betweenness'] = self.X_train['recipient_id'].map(betweenness_scores).fillna(0).astype('float32')
            
            # Extract Top 10 Bridge Accounts
            top_10_betweenness = sorted(betweenness_scores.items(), key=lambda x: x[1], reverse=True)[:10]
            logger.info("======= TOP 10 ACCOUNTS - BETWEENNESS CENTRALITY =======")
            for rank, (node, score) in enumerate(top_10_betweenness, 1):
                logger.info(f"Rank {rank}: Account {node} | Score: {score:.6f}")
            logger.info("=======================================================")
            del betweenness_scores

        # Clustering Coefficient
        if self.config["network"]["algorithms"]["clustering_coefficient"]:
            logger.info("Computing Clustering Coefficient...")
            clustering_scores = nx.clustering(self.G)
            self.X_train['nw_clustering'] = self.X_train['sender_id'].map(clustering_scores).fillna(0).astype('float32')
            del clustering_scores

    def detect_communities(self):
        if self.G is None:
            raise ValueError("Graph not initialized.")
            
        print("\n=== RUNNING LOUVAIN COMMUNITY DETECTION ===")

        # 1. Convert to Undirected Graph 
        G_undirected = self.G.to_undirected()
        print(f"Converted graph for Louvain: {G_undirected.number_of_nodes()} nodes.")

        # 2. Compute Louvain partition with seed stabilization
        print("Computing partitions (maximizing modularity)...")
        partition = community_louvain.best_partition(G_undirected, random_state=self.seed)

        # 3. Map communities to our DataFrame
        print("Mapping community IDs back to the training dataset...")
        self.X_train['nw_community'] = self.X_train['sender_id'].map(partition).fillna(-1).astype(int)

        # 4. Insights / Statistics
        num_communities = len(set(partition.values()))
        print(f"Success! Found {num_communities} distinct communities in the network.")

        # Check how fraud is distributed across these communities
        if 'isFraud' in self.X_train.columns:
            fraud_by_community = self.X_train[self.X_train['isFraud'] == 1]['nw_community'].value_counts().head(10)
            print("\nTop 10 Communities with the highest number of FRAUD cases:")
            print(fraud_by_community)
            
        # Clean up immediately after execution
        del G_undirected, partition
        gc.collect()

    def scan_for_cycles(self):
        """Looks for financial loops (layering placement cycles)."""
        logger.info("\n--- 3. DETECTING TRANSACTIONAL LOOPS (AML CYCLES) ---")
        try:
            cycle = nx.find_cycle(self.G, orientation="original")
            logger.warning(f"Suspicious transaction loop discovered! Path: {cycle}")
        except nx.NetworkXNoCycle:
            logger.info("No explicit structural loops detected in this temporal network slice.")

    def export_artifacts(self):
        """Saves both the heavy NetworkX object and the enriched pandas dataframe."""
        os.makedirs("data/processed", exist_ok=True)
        
        # Serialize the network graph
        graph_out = "data/processed/network_graph.gpickle"
        logger.info(f"Saving graph object to: {graph_out}")
        with open(graph_out, "wb") as f:
            pickle.dump(self.G, f, protocol=pickle.HIGHEST_PROTOCOL)
            
        # Export the features Parquet
        df_out = "data/processed/X_train_network_features.parquet"
        logger.info(f"Exporting enriched dataset to: {df_out}")
        self.X_train.to_parquet(df_out, index=False)

        # EXPORT FOR API LOOKUP: Isolate accounts topological features
        logger.info("Extracting topological lookup table for real-time API inference...")
        
        # We gather unique senders and recipients stats
        senders_df = self.X_train[['sender_id', 'nw_pagerank', 'nw_clustering', 'nw_community']].drop_duplicates(subset=['sender_id']).rename(columns={'sender_id': 'account_id'})
        recipients_df = self.X_train[['recipient_id', 'nw_indegree', 'nw_betweenness']].drop_duplicates(subset=['recipient_id']).rename(columns={'recipient_id': 'account_id'})
        
        # Merge into a single global account lookup database
        network_lookup = pd.merge(senders_df, recipients_df, on='account_id', how='outer').fillna(0)
        
        lookup_out = "data/processed/network_lookup.parquet"
        network_lookup.to_parquet(lookup_out, index=False)
        logger.info(f"Lookup table successfully saved to {lookup_out} ({len(network_lookup)} accounts mapped).")

    def run_pipeline(self):
        """Orchestrates the entire network engineering stack."""
        logger.info("=== STARTING NETWORK ANALYSIS PIPELINE ===")
        self.load_data_and_build_graph()
        self.compute_centralities()
        self.detect_communities()
        self.scan_for_cycles()
        self.export_artifacts()
        
        # Free memory reference
        del self.G
        gc.collect()
        logger.info("=== NETWORK ANALYSIS PIPELINE COMPLETE ===")
        return self.X_train

if __name__ == "__main__":
    analyzer = NetworkAnalyzer()
    analyzer.run_pipeline()