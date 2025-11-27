from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Import our custom modules
try:
    from genetic_analysis import (
        DNASequenceAnalyzer, GeneExpressionAnalyzer, BrainGeneNetworkAnalyzer
    )
    from neural_models import (
        BrainInspiredNetwork, CognitiveModel, NeuralPlasticityModel, 
        BrainActivitySimulator, create_brain_inspired_classifier
    )
    from data_utils import (
        GeneticDataProcessor, ExpressionDataProcessor, 
        NeuralDataProcessor, DatasetManager
    )
    from visualization import (
        GeneticVisualizer, NetworkVisualizer, NeuralVisualizer
    )
except ImportError as e:
    print(f"Warning: Could not import custom modules: {e}")
    print("Some advanced features may not be available.")

MODEL_PATH = "model.joblib"
DATA_DIR = "data"
OUTPUT_DIR = "output"


class ComprehensiveMLPipeline:
    """Main pipeline integrating all analysis modules."""
    
    def __init__(self):
        self.model_path = MODEL_PATH
        self.data_dir = Path(DATA_DIR)
        self.output_dir = Path(OUTPUT_DIR)
        
        # Create directories
        self.data_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize processors
        self.genetic_processor = GeneticDataProcessor()
        self.expression_processor = ExpressionDataProcessor()
        self.neural_processor = NeuralDataProcessor()
        self.dataset_manager = DatasetManager(str(self.data_dir))
        
        # Initialize visualizers
        self.genetic_viz = GeneticVisualizer()
        self.network_viz = NetworkVisualizer()
        self.neural_viz = NeuralVisualizer()
        
        # Initialize analysis modules
        self.dna_analyzer = DNASequenceAnalyzer()
        self.expression_analyzer = GeneExpressionAnalyzer()
        self.brain_analyzer = BrainGeneNetworkAnalyzer()
        self.cognitive_model = CognitiveModel()
        self.brain_simulator = BrainActivitySimulator()
    
    def run_genetic_analysis_demo(self) -> Dict:
        """Run comprehensive genetic analysis demo."""
        print("\n=== Genetic Analysis Pipeline ===")
        results = {}
        
        # 1. DNA Sequence Analysis
        print("\n1. Analyzing DNA sequences...")
        sample_dna = self.dna_analyzer.generate_synthetic_dna(500, gc_content=0.6)
        results['dna_sequence'] = {
            'length': len(sample_dna),
            'gc_content': self.dna_analyzer.calculate_gc_content(sample_dna),
            'tata_positions': self.dna_analyzer.find_motifs(sample_dna, "TATAAA")
        }
        
        # Visualize DNA sequence
        fig = self.genetic_viz.plot_dna_sequence(sample_dna[:100])
        fig.savefig(self.output_dir / 'dna_sequence.png', dpi=150, bbox_inches='tight')
        print(f"DNA sequence visualization saved to {self.output_dir / 'dna_sequence.png'}")
        
        # 2. Gene Expression Analysis
        print("\n2. Analyzing gene expression...")
        expression_data = self.expression_analyzer.generate_expression_data(
            n_genes=200, n_samples=50
        )
        
        # Normalize expression data
        normalized_data = self.expression_processor.normalize_expression(
            expression_data, method='zscore'
        )
        
        # Find differentially expressed genes
        condition1_samples = [f"SAMPLE_{i:03d}" for i in range(25)]
        condition2_samples = [f"SAMPLE_{i:03d}" for i in range(25, 50)]
        
        deg_results = self.expression_analyzer.identify_differentially_expressed_genes(
            expression_data, condition1_samples, condition2_samples
        )
        
        results['gene_expression'] = {
            'total_genes': expression_data.shape[1],
            'total_samples': expression_data.shape[0],
            'deg_count': len(deg_results)
        }
        
        # Visualize expression heatmap
        fig = self.genetic_viz.plot_gene_expression_heatmap(normalized_data, top_genes=30)
        fig.savefig(self.output_dir / 'expression_heatmap.png', dpi=150, bbox_inches='tight')
        print(f"Expression heatmap saved to {self.output_dir / 'expression_heatmap.png'}")
        
        # 3. Brain Gene Network Analysis
        print("\n3. Analyzing brain gene networks...")
        brain_network = self.brain_analyzer.generate_brain_gene_network(n_genes_per_category=15)
        hub_genes = self.brain_analyzer.identify_hub_genes(brain_network, threshold=0.4)
        
        results['brain_network'] = {
            'network_size': brain_network.shape[0],
            'hub_genes': hub_genes[:5]
        }
        
        # Visualize gene network
        fig = self.network_viz.plot_gene_network(brain_network, threshold=0.4, max_nodes=30)
        fig.savefig(self.output_dir / 'brain_gene_network.png', dpi=150, bbox_inches='tight')
        print(f"Brain gene network saved to {self.output_dir / 'brain_gene_network.png'}")
        
        return results
    
    def run_neural_analysis_demo(self) -> Dict:
        """Run comprehensive neural analysis demo."""
        print("\n=== Neural Analysis Pipeline ===")
        results = {}
        
        # 1. Brain Activity Simulation
        print("\n1. Simulating brain activity...")
        eeg_data = self.brain_simulator.generate_eeg_signal(duration=5.0, channels=8)
        brain_states = self.brain_simulator.simulate_brain_states(n_states=3, duration=2.0)
        
        results['brain_activity'] = {
            'eeg_channels': len(eeg_data['channel_names']),
            'duration_seconds': len(eeg_data['time']) / eeg_data['sampling_rate'],
            'brain_states': list(brain_states.keys())
        }
        
        # Visualize EEG signals
        fig = self.neural_viz.plot_eeg_signals(
            eeg_data['signals'][:4], eeg_data['channel_names'][:4], 
            eeg_data['sampling_rate'], duration=3.0
        )
        fig.savefig(self.output_dir / 'eeg_signals.png', dpi=150, bbox_inches='tight')
        print(f"EEG signals saved to {self.output_dir / 'eeg_signals.png'}")
        
        # Analyze frequency content
        freq_analysis = self.brain_simulator.analyze_frequency_content(eeg_data['signals'][0])
        fig = self.neural_viz.plot_frequency_spectrum(
            eeg_data['signals'][0], eeg_data['sampling_rate']
        )
        fig.savefig(self.output_dir / 'frequency_spectrum.png', dpi=150, bbox_inches='tight')
        print(f"Frequency spectrum saved to {self.output_dir / 'frequency_spectrum.png'}")
        
        # 2. Cognitive Modeling
        print("\n2. Testing cognitive models...")
        
        # Store and recall memories
        memory_patterns = [
            np.array([1, 0, 1, 0, 1]),
            np.array([0, 1, 0, 1, 0]),
            np.array([1, 1, 0, 0, 1])
        ]
        
        for i, pattern in enumerate(memory_patterns):
            self.cognitive_model.store_memory(pattern, f"Pattern_{i+1}")
        
        # Test memory recall
        query_pattern = np.array([1, 0, 1, 1, 0])
        matches = self.cognitive_model.recall_memory(query_pattern, threshold=0.4)
        
        results['cognitive_model'] = {
            'stored_memories': len(memory_patterns),
            'recalled_matches': len(matches)
        }
        
        return results
    
    def run_ml_classification_demo(self) -> Dict:
        """Run machine learning classification on synthetic biological data."""
        print("\n=== ML Classification Pipeline ===")
        results = {}
        
        # Generate synthetic biological dataset
        print("\n1. Generating synthetic biological dataset...")
        X, y = make_classification(
            n_samples=500, n_features=20, n_classes=3, 
            n_informative=15, n_redundant=5,
            random_state=42
        )
        
        # Create feature names (simulating gene expression features)
        feature_names = [f"GENE_EXPR_{i:03d}" for i in range(X.shape[1])]
        X_df = pd.DataFrame(X, columns=feature_names)
        y_series = pd.Series(y, name='phenotype')
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_df, y_series, test_size=0.3, random_state=42, stratify=y_series
        )
        
        results['dataset'] = {
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'n_classes': len(np.unique(y)),
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
        
        # 2. Train multiple models
        print("\n2. Training multiple ML models...")
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'BrainInspired': create_brain_inspired_classifier(X.shape[1], len(np.unique(y))),
            'SGD': SGDClassifier(random_state=42, max_iter=1000)
        }
        
        model_results = {}
        for name, model in models.items():
            print(f"Training {name}...")
            
            # Create pipeline with scaling
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', model)
            ])
            
            # Train model
            pipeline.fit(X_train, y_train)
            
            # Evaluate
            train_pred = pipeline.predict(X_train)
            test_pred = pipeline.predict(X_test)
            
            train_acc = accuracy_score(y_train, train_pred)
            test_acc = accuracy_score(y_test, test_pred)
            
            model_results[name] = {
                'train_accuracy': train_acc,
                'test_accuracy': test_acc
            }
            
            print(f"{name} - Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
        
        results['models'] = model_results
        
        # Save best model
        best_model_name = max(model_results.keys(), 
                            key=lambda x: model_results[x]['test_accuracy'])
        best_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', models[best_model_name])
        ])
        best_pipeline.fit(X_train, y_train)
        
        # Save model
        model_data = {
            'pipeline': best_pipeline,
            'feature_names': feature_names,
            'model_type': best_model_name,
            'performance': model_results[best_model_name]
        }
        
        joblib.dump(model_data, self.model_path)
        print(f"\nBest model ({best_model_name}) saved to {self.model_path}")
        
        results['best_model'] = best_model_name
        
        return results
    
    def generate_comprehensive_report(self, genetic_results: Dict, 
                                    neural_results: Dict, 
                                    ml_results: Dict) -> None:
        """Generate comprehensive analysis report."""
        report = {
            'analysis_summary': {
                'genetic_analysis': genetic_results,
                'neural_analysis': neural_results,
                'ml_classification': ml_results
            },
            'files_generated': [
                'dna_sequence.png',
                'expression_heatmap.png',
                'brain_gene_network.png',
                'eeg_signals.png',
                'frequency_spectrum.png',
                'model.joblib'
            ],
            'recommendations': [
                'Explore cross-validation for more robust model evaluation',
                'Implement feature selection to identify most informative genes',
                'Add statistical testing for differential expression analysis',
                'Consider ensemble methods combining multiple model types',
                'Implement real-time brain signal processing capabilities'
            ]
        }
        
        report_path = self.output_dir / 'analysis_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"\nComprehensive report saved to {report_path}")


# Legacy functions for backward compatibility
def make_classifier(model: str = "rf", random_state: int = 42, 
                   n_estimators: int | None = None, warm_start: bool = False):
    """Create a classifier instance based on the requested model string."""
    if model in ("rf", "random_forest"):
        params = {"random_state": random_state}
        if n_estimators is not None:
            params["n_estimators"] = n_estimators
        if warm_start:
            params["warm_start"] = True
        return RandomForestClassifier(**params)
    return SGDClassifier(random_state=random_state, max_iter=1000, tol=1e-3)


def build_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def train_iris_model(test_size: float = 0.2, random_state: int = 42, 
                    model: str = "rf", n_estimators: int = 100, 
                    chunk_size: int = 10, verbose: bool = False) -> float:
    """Train model on Iris dataset (legacy function)."""
    data = load_iris()
    X = data.data
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if model in ("rf", "random_forest") and verbose:
        if chunk_size <= 0:
            chunk_size = 10
        clf = make_classifier("rf", random_state=random_state, 
                            n_estimators=chunk_size, warm_start=True)
        pipe = build_pipeline(clf)

        for n in range(chunk_size, n_estimators + 1, chunk_size):
            clf.set_params(n_estimators=n)
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            acc = accuracy_score(y_test, preds)
            print(f"Trained {n} trees — Test accuracy: {acc:.4f}")

        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(classification_report(y_test, preds, target_names=data.target_names))
    else:
        clf = make_classifier(model, random_state=random_state, n_estimators=n_estimators)
        pipe = build_pipeline(clf)
        pipe.fit(X_train, y_train)

        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, target_names=data.target_names))

    joblib.dump({"pipeline": pipe, "target_names": list(data.target_names)}, MODEL_PATH)
    print(f"Saved trained model to '{MODEL_PATH}'")
    return acc


def predict(sample: Sequence[float]) -> None:
    """Make prediction using saved model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Run training first.")

    obj = joblib.load(MODEL_PATH)
    pipe: Pipeline = obj["pipeline"]
    target_names = obj.get("target_names")

    arr = np.array(sample, dtype=float).reshape(1, -1)
    pred = int(pipe.predict(arr)[0])
    proba = None
    if hasattr(pipe.named_steps.get('clf', pipe.named_steps.get('classifier')), "predict_proba"):
        proba_method = getattr(pipe.named_steps.get('clf', pipe.named_steps.get('classifier')), "predict_proba")
        proba = proba_method(arr)[0].tolist()

    out = {
        "predicted_label": pred,
        "predicted_name": target_names[pred] if target_names is not None else str(pred),
        "probabilities": proba,
    }
    print(json.dumps(out, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Comprehensive ML Pipeline for Genetic and Neural Analysis"
    )
    sub = parser.add_subparsers(dest="cmd")

    # Comprehensive analysis command
    p_comprehensive = sub.add_parser("comprehensive", 
                                   help="Run comprehensive genetic and neural analysis")
    p_comprehensive.add_argument("--genetic", action="store_true", 
                               help="Run genetic analysis")
    p_comprehensive.add_argument("--neural", action="store_true", 
                               help="Run neural analysis")
    p_comprehensive.add_argument("--ml", action="store_true", 
                               help="Run ML classification")

    # Legacy Iris training command
    p_train = sub.add_parser("train", help="Train a model on Iris dataset")
    p_train.add_argument("--test-size", type=float, default=0.2)
    p_train.add_argument("--random-state", type=int, default=42)
    p_train.add_argument("--model", choices=["rf", "random_forest", "sgd"], default="rf")
    p_train.add_argument("--n-estimators", type=int, default=100)
    p_train.add_argument("--chunk-size", type=int, default=10)
    p_train.add_argument("--verbose", action="store_true")

    # Prediction command
    p_predict = sub.add_parser("predict", help="Make prediction using saved model")
    p_predict.add_argument("features", nargs="+", type=float, 
                         help="Feature values for prediction")

    # Demo commands
    p_demo = sub.add_parser("demo", help="Run analysis demos")
    p_demo.add_argument("--genetic", action="store_true", help="Genetic analysis demo")
    p_demo.add_argument("--neural", action="store_true", help="Neural analysis demo")
    p_demo.add_argument("--all", action="store_true", help="Run all demos")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    # Initialize pipeline
    pipeline = ComprehensiveMLPipeline()
    
    if args.cmd == "comprehensive":
        print("Starting Comprehensive Analysis Pipeline...")
        
        genetic_results = {}
        neural_results = {}
        ml_results = {}
        
        if args.genetic or (not args.neural and not args.ml):
            genetic_results = pipeline.run_genetic_analysis_demo()
        
        if args.neural or (not args.genetic and not args.ml):
            neural_results = pipeline.run_neural_analysis_demo()
        
        if args.ml or (not args.genetic and not args.neural):
            ml_results = pipeline.run_ml_classification_demo()
        
        # Generate comprehensive report
        pipeline.generate_comprehensive_report(genetic_results, neural_results, ml_results)
        
        print("\n=== Analysis Complete ===")
        print(f"Results saved in: {pipeline.output_dir}")
        print(f"Data files saved in: {pipeline.data_dir}")
    
    elif args.cmd == "train":
        train_iris_model(
            test_size=args.test_size, random_state=args.random_state,
            model=args.model, n_estimators=args.n_estimators,
            chunk_size=args.chunk_size, verbose=args.verbose
        )
    
    elif args.cmd == "predict":
        predict(args.features)
    
    elif args.cmd == "demo":
        if args.all or args.genetic:
            pipeline.run_genetic_analysis_demo()
        if args.all or args.neural:
            pipeline.run_neural_analysis_demo()
        if args.all and not args.genetic and not args.neural:
            pipeline.run_ml_classification_demo()
    
    else:
        print("Running default comprehensive analysis...")
        genetic_results = pipeline.run_genetic_analysis_demo()
        neural_results = pipeline.run_neural_analysis_demo()
        ml_results = pipeline.run_ml_classification_demo()
        pipeline.generate_comprehensive_report(genetic_results, neural_results, ml_results)
        
        print("\n=== Default Analysis Complete ===")
        print(f"Check {pipeline.output_dir} for results and visualizations")


if __name__ == "__main__":
    main()