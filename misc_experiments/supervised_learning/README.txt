# CS7641 Assignment 1 Supervised Learning

# Link to source code
https://gatech.box.com/s/9t5zfxkq4ss3654eyvu9pcrd3yau99q2

# Environment
First, ensure you have the necessary libraries installed
1. Install required packages `pip3 install pandas scikit-learn numpy matplotlib`

# Preprocessing (Optional)
This might not work for all data as some input video are not in the zipped folder due to size limit.
Each preprocessing are using individual executable files for easier debug and data inspection. These step only need to be run once.
1. Run `src/company_data_collector.py` to produce `"data/us_company_data_clean.csv"`
2. Run `src/company_data_buy_sell_collector.py` to run search to fill in analyst rating for each of the company stock in `"data/us_company_data_clean.csv"`. The analyst rating will be the label we want to classify on.
3. Run `src/company_data_joiner.py` to combine data and label.

# Training
1. Run `./run_trainer.sh`
This script will launch `trainer.py` and generate the required metrics in the `output` folder
