# Operational Aware Interactive Planning framework (PaiP)

## Description

This project provides a robust framework for evaluating and benchmarking algorithms or systems through simulation and stress testing. It is designed to help developers and engineers assess baseline performance and system robustness under varying workloads. The repository includes two primary Python scripts:

- **`baseline_comparison.py`**: Executes a baseline comparison simulation to establish reference performance metrics.
- **`stress_testing.py`**: Conducts comprehensive stress testing to evaluate system stability and performance under demanding conditions.

Both scripts are self-contained and require no additional command-line arguments, ensuring ease of use and reproducibility.

## Prerequisites

Before running the scripts, ensure the following software is installed:

- Python 3.7 or higher
- pip (Python package manager)
- The following Python libraries (installable via `requirements.txt`):
  - numpy
  - pandas
  - matplotlib

## Installation

Follow these steps to set up the project environment:

```bash
# Clone the repository
git https://github.com/Travelers-lab/operational_aware_planner.git
cd operational_aware_plann

# (Optional) Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install required Python dependencies
pip install -r requirements.txt
```

## Usage
Both scripts are designed to be executed directly from the command line without any additional parameters.

1. Baseline Comparison Simulation
To run the baseline comparison simulation:
```bash
python baseline_comparison.py
```
2. Stress Testing
To execute the stress testing script:
```bash
python stress_testing.py
```
Output
`baseline_comparison.py`:
Upon execution, this script will perform baseline simulations and output performance metrics. Results will be displayed in the console and relevant plots or data files will be saved in the results/ directory.

`stress_testing.py`:
This script will run a series of stress tests, printing progress and summary statistics to the console. Detailed logs and any generated plots will also be saved in the results/ directory for further analysis.

## License
License Type: MIT License
Copyright Notice:
Copyright (c) 2024 Travelers-lab

Permissions:
 - Modification
 - Distribution
 - Private use

For business cooperation inquiries, please contact 2210991@tongji.edu.cn.