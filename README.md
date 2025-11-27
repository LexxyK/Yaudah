# Comprehensive ML Pipeline for Computational Biology

This repository contains a comprehensive machine learning pipeline designed for computational biology research, specifically focusing on genetic analysis and neural modeling.

## Project Structure

```
.
├── main.py                 # Main pipeline orchestrator
├── genetic_analysis.py     # DNA sequence and gene expression analysis
├── neural_models.py        # Brain-inspired neural network models
├── data_utils.py          # Data preprocessing and feature extraction
├── visualization.py       # Plotting and visualization tools
├── requirements.txt       # Python dependencies
├── data/                  # Data storage directory
└── output/               # Results and visualizations
```

## Features

### Genetic Analysis Module
- **DNA Sequence Analysis**: GC content, motif finding, mutation detection
- **Gene Expression Analysis**: Differential expression, clustering, pathway analysis
- **Brain Gene Networks**: Hub gene identification, knockout simulations
- **Protein Translation**: DNA to protein sequence conversion

### Neural Models Module
- **Brain-Inspired Architectures**: Cortical column models, cognitive processing
- **Neural Plasticity**: Hebbian learning, STDP (Spike-Timing Dependent Plasticity)
- **Brain Activity Simulation**: EEG signal generation, brain state modeling
- **Memory Systems**: Working memory, long-term memory, pattern recall

### Data Processing Module
- **Genetic Data Processing**: DNA encoding (one-hot, k-mer), variant analysis
- **Expression Data Processing**: Normalization, batch correction, feature selection
- **Neural Data Processing**: EEG preprocessing, time/frequency domain features
- **Dataset Management**: Data loading/saving, train/test splits

### Visualization Module
- **Genetic Visualizations**: DNA sequences, expression heatmaps, mutation spectra
- **Network Visualizations**: Gene co-expression networks, brain connectivity
- **Neural Visualizations**: EEG signals, frequency spectra, brain topography

## Installation

1. **Create virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # or
   .venv\Scripts\activate     # Windows
   ```

2. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Usage

### Quick Start - Comprehensive Analysis
Run the full analysis pipeline:
```bash
python main.py comprehensive
```

### Specific Analysis Modules
Run individual analysis components:
```bash
# Genetic analysis only
python main.py comprehensive --genetic

# Neural analysis only
python main.py comprehensive --neural

# ML classification only
python main.py comprehensive --ml
```

### Demo Mode
Run demonstrations of specific modules:
```bash
# All demos
python main.py demo --all

# Genetic analysis demo
python main.py demo --genetic

# Neural analysis demo
python main.py demo --neural
```

### Legacy Iris Classification
Train a model on the classic Iris dataset:
```bash
# Basic training
python main.py train

# Advanced training with options
python main.py train --model rf --n-estimators 200 --verbose

# Make predictions
python main.py predict 5.1 3.5 1.4 0.2
```

## Analysis Outputs

The pipeline generates several types of outputs in the `output/` directory:

### Visualizations
- `dna_sequence.png` - DNA sequence visualization
- `expression_heatmap.png` - Gene expression heatmap
- `brain_gene_network.png` - Brain gene co-expression network
- `eeg_signals.png` - Simulated EEG signals
- `frequency_spectrum.png` - Neural signal frequency analysis

### Data Files
- `model.joblib` - Trained machine learning model
- `analysis_report.json` - Comprehensive analysis summary

### Generated Datasets
Stored in `data/` directory with metadata

## Scientific Applications

### Computational Biology
- **Gene Expression Profiling**: Identify disease biomarkers
- **Regulatory Network Analysis**: Understand gene interactions
- **Mutation Impact Assessment**: Predict functional consequences
- **Pathway Enrichment**: Discover biological processes

### Neuroscience Research
- **Brain Connectivity Analysis**: Map neural networks
- **EEG Signal Processing**: Analyze brain activity patterns
- **Cognitive Modeling**: Simulate memory and learning
- **Neural Plasticity**: Model synaptic changes

### Machine Learning Applications
- **Feature Engineering**: Extract biological features
- **Multi-modal Integration**: Combine genetic and neural data
- **Pattern Recognition**: Identify biological signatures
- **Predictive Modeling**: Forecast biological outcomes

## Research Ethics

This software is designed for legitimate scientific research in computational biology and neuroscience. Please ensure:

- Compliance with institutional ethics guidelines
- Proper data privacy and security measures
- Appropriate use of synthetic vs. real biological data
- Citation of relevant scientific literature

## Support

For questions or issues:
1. Check the documentation and examples
2. Review the code comments and docstrings
3. Open an issue on the repository
4. Contact the development team

---

**Disclaimer**: This software is for research and educational purposes only. Always validate results with appropriate statistical methods and domain expertise.
