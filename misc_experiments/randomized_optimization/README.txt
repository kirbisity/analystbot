# CS7641 Assignment 2 Randomized Optimization

# Link to source code
https://gatech.box.com/s/b456zcyyhmzgiotuo4c3iltiedqlbeiq

# Environment
First, ensure you have the necessary libraries installed
1. Make sure Python3 is avalible on your machine.
2. Install required packages `pip3 install pandas scikit-learn numpy matplotlib`
3. This project uses `mlrose_hiive`, mlrose can be found in this project directory, install by running `pip install ./mlrose_directory/.`

# Running the experiments
1. Quickstart by running `./run_experiment.sh`, it will run all 3 optimization problems and the neural network weight optimization.
2. Run individual problems with
* `python3 src/experiment.py --problem "8_queens"`
* `python3 src/experiment.py --problem "knapsack"`
* `python3 src/experiment.py --problem "classifier_features"`
3. Run neural network weight optimization with `python3 src/experiment_neural_networks.py`
4. Change what is run by finding the `CONFIG` section in the following files
src/experiment.py
```
    optimization_methods = {
        "RHC": {"run": 1},
        "SA": {"run": 1},
        "GA": {"run": 1},
        "MIMIC": {"run": 1},
    }
```
src/experiment_neural_networks.py
```
    optimization_methods = {
        "backprop": {"run": 1, "validationCurve": 0},
        "RHC": {"run": 1, "validationCurve": 0},
        "SA": {"run": 1, "validationCurve": 0},
        "GA": {"run": 1, "validationCurve": 0},
    }
```
