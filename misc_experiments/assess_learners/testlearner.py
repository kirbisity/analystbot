""""""    
"""    
Test a learner.  (c) 2015 Tucker Balch    
    
Copyright 2018, Georgia Institute of Technology (Georgia Tech)    
Atlanta, Georgia 30332    
All Rights Reserved    
    
Template code for CS 4646/7646    
    
Georgia Tech asserts copyright ownership of this template and all derivative    
works, including solutions to the projects assigned in this course. Students    
and other users of this template code are advised not to share it with others    
or to make it available on publicly viewable websites including repositories    
such as github and gitlab.  This copyright statement should not be removed    
or edited.    
    
We do grant permission to share solutions privately with non-students such    
as potential employers. However, sharing with other current or future    
students of CS 7646 is prohibited and subject to being investigated as a    
GT honor code violation.    
    
-----do not edit anything above this line---    
"""    
    
import math    
import sys    
    
import numpy as np    

import matplotlib.pyplot as plt
import LinRegLearner as lrl
import DTLearner as dt
import RTLearner as rt
import BagLearner as bl
import InsaneLearner as it
import time

def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def max_error(y_true, y_pred):
    return np.max(np.abs(y_true - y_pred))

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

def baseTest(train_x, train_y, test_x, test_y):
    learner = lrl.LinRegLearner(verbose=True)  # create a LinRegLearner    
    learner.add_evidence(train_x, train_y)  # train it    
    pred_y = learner.query(train_x)  # get the predictions

    rmse = math.sqrt(((train_y - pred_y) ** 2).sum() / train_y.shape[0])    
    print()    
    print("In sample results")    
    print(f"RMSE: {rmse}")    
    c = np.corrcoef(pred_y, y=train_y)    
    print(f"corr: {c[0,1]}")    
    
    # evaluate out of sample    
    pred_y = learner.query(test_x)  # get the predictions    
    rmse = math.sqrt(((test_y - pred_y) ** 2).sum() / test_y.shape[0])    
    print()    
    print("Out of sample results")    
    print(f"RMSE: {rmse}")    
    c = np.corrcoef(pred_y, y=test_y)    
    print(f"corr: {c[0,1]}")    


def experiment1(train_x, train_y, test_x, test_y):
    leaf_sizes = [i for i in range(1, 50, 5)]
    train_rmse = []
    train_corr = []
    test_rmse = []
    test_corr = []

    for leaf_size in leaf_sizes:
        learner = dt.DTLearner(leaf_size = leaf_size, verbose = False)
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)

        rmse = math.sqrt(((train_y - pred_y) ** 2).sum() / train_y.shape[0])    

        c = np.corrcoef(pred_y, y=train_y)    
        train_rmse.append(rmse)
        train_corr.append(c[0,1])
        
        # evaluate out of sample    
        pred_y = learner.query(test_x)  # get the predictions    
        rmse = math.sqrt(((test_y - pred_y) ** 2).sum() / test_y.shape[0])    
        c = np.corrcoef(pred_y, y=test_y)
        test_rmse.append(rmse)
        test_corr.append(c[0,1])

    plt.figure(figsize=(10, 6))
    plt.plot(leaf_sizes, train_rmse, label='In-Sample RMSE', marker='o')
    plt.plot(leaf_sizes, test_rmse, label='Out-of-Sample RMSE', marker='o')
    plt.xlabel('Leaf Size')
    plt.ylabel('RMSE')
    plt.ylim(0, 0.01)
    plt.title('RMSE vs Leaf Size (DT Learner)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'Experiment1.png')
    plt.clf


def experiment2(train_x, train_y, test_x, test_y):
    leaf_sizes = [i for i in range(1, 50, 5)]
    train_rmse = []
    train_corr = []
    test_rmse = []
    test_corr = []

    for leaf_size in leaf_sizes:
        learner = bl.BagLearner(learner = dt.DTLearner, kwargs = {"leaf_size":leaf_size}, bags = 20, boost = False, verbose = False)  
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)

        rmse = math.sqrt(((train_y - pred_y) ** 2).sum() / train_y.shape[0])    

        c = np.corrcoef(pred_y, y=train_y)    
        train_rmse.append(rmse)
        train_corr.append(c[0,1])
        
        # evaluate out of sample    
        pred_y = learner.query(test_x)  # get the predictions    
        rmse = math.sqrt(((test_y - pred_y) ** 2).sum() / test_y.shape[0])    
        c = np.corrcoef(pred_y, y=test_y)
        test_rmse.append(rmse)
        test_corr.append(c[0,1])

    plt.figure(figsize=(10, 6))
    plt.plot(leaf_sizes, train_rmse, label='In-Sample RMSE', marker='o')
    plt.plot(leaf_sizes, test_rmse, label='Out-of-Sample RMSE', marker='o')
    plt.xlabel('Leaf Size')
    plt.ylabel('RMSE')
    plt.ylim(0, 0.01)
    plt.title('RMSE vs Leaf Size (DT Learner with bagging)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'Experiment2.png')
    plt.clf


def experiment3(train_x, train_y, test_x, test_y):
    leaf_sizes = [i for i in range(1, 50, 5)]
    dt_mae_train = []
    dt_mae_test = []
    rt_mae_train = []
    rt_mae_test = []

    dt_r2_train = []
    dt_r2_test = []
    rt_r2_train = []
    rt_r2_test = []

    dt_mxe_train = []
    dt_mxe_test = []
    rt_mxe_train = []
    rt_mxe_test = []

    dt_time_train = []
    rt_time_train = []

    for leaf_size in leaf_sizes:

        dt_learner = dt.DTLearner(leaf_size = leaf_size, verbose = False)
        rt_learner = rt.RTLearner(leaf_size = leaf_size, verbose = False)

        start_time = time.time()
        dt_learner.add_evidence(train_x, train_y)
        dt_time_train.append(time.time() - start_time)
        
        start_time = time.time()
        rt_learner.add_evidence(train_x, train_y)
        rt_time_train.append(time.time() - start_time)

        dt_pred_y = dt_learner.query(train_x)
        rt_pred_y = rt_learner.query(train_x)

        dt_mae = mean_absolute_error(train_y, dt_pred_y)
        rt_mae = mean_absolute_error(train_y, rt_pred_y)
        dt_r2 = r2_score(train_y, dt_pred_y)
        rt_r2 = r2_score(train_y, rt_pred_y)
        dt_max_error = max_error(train_y, dt_pred_y)
        rt_max_error = max_error(train_y, rt_pred_y)

        dt_mae_train.append(dt_mae)
        rt_mae_train.append(rt_mae)
        dt_r2_train.append(dt_r2)
        rt_r2_train.append(rt_r2)
        dt_mxe_train.append(dt_max_error)
        rt_mxe_train.append(rt_max_error)
        
        # evaluate out of sample    
        dt_pred_y = dt_learner.query(test_x)
        rt_pred_y = rt_learner.query(test_x)

        dt_mae = mean_absolute_error(test_y, dt_pred_y)
        rt_mae = mean_absolute_error(test_y, rt_pred_y)
        dt_r2 = r2_score(test_y, dt_pred_y)
        rt_r2 = r2_score(test_y, rt_pred_y)
        dt_max_error = max_error(test_y, dt_pred_y)
        rt_max_error = max_error(test_y, rt_pred_y)

        dt_mae_test.append(dt_mae)
        rt_mae_test.append(rt_mae)
        dt_r2_test.append(dt_r2)
        rt_r2_test.append(rt_r2)
        dt_mxe_test.append(dt_max_error)
        rt_mxe_test.append(rt_max_error)

    plt.figure(figsize=(10, 6))
    plt.plot(leaf_sizes, dt_mae_train, label='DTLearner MAE Train', marker='o')
    plt.plot(leaf_sizes, dt_mae_test, label='DTLearner MAE Test', marker='o')
    plt.plot(leaf_sizes, rt_mae_train, label='RTLearner MAE Train', marker='o')
    plt.plot(leaf_sizes, rt_mae_test, label='RTLearner MAE Test', marker='o')
    plt.xlabel('Leaf Size')
    plt.ylabel('MAE')
    plt.title('MAE vs Leaf Size (DT Learner vs RT Learner)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'Experiment3_mae.png')
    plt.clf

    plt.figure(figsize=(10, 6))
    plt.plot(leaf_sizes, dt_r2_train, label='DTLearner R2 Train', marker='o')
    plt.plot(leaf_sizes, dt_r2_test, label='DTLearner R2 Test', marker='o')
    plt.plot(leaf_sizes, rt_r2_train, label='RTLearner R2 Train', marker='o')
    plt.plot(leaf_sizes, rt_r2_test, label='RTLearner R2 Test', marker='o')
    plt.xlabel('Leaf Size')
    plt.ylabel('R2')
    plt.title('R2 vs Leaf Size (DT Learner vs RT Learner)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'Experiment3_r2.png')
    plt.clf

    plt.figure(figsize=(10, 6))
    plt.plot(leaf_sizes, dt_mxe_train, label='DTLearner Max Error Train', marker='o')
    plt.plot(leaf_sizes, dt_mxe_test, label='DTLearner Max Error Test', marker='o')
    plt.plot(leaf_sizes, rt_mxe_train, label='RTLearner Max Error Train', marker='o')
    plt.plot(leaf_sizes, rt_mxe_test, label='RTLearner Max Error Test', marker='o')
    plt.xlabel('Leaf Size')
    plt.ylabel('Max Error')
    plt.title('Max Error vs Leaf Size (DT Learner vs RT Learner)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'Experiment3_mxe.png')
    plt.clf

    plt.figure(figsize=(10, 6))
    plt.plot(leaf_sizes, dt_time_train, label='DTLearner Time to Train', marker='o')
    plt.plot(leaf_sizes, rt_time_train, label='RTLearner Time to Train', marker='o')
    plt.xlabel('Leaf Size')
    plt.ylabel('Time to Train (seconds)')
    plt.title('Time to Train (DT Learner vs RT Learner)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'Experiment3_ttt.png')
    plt.clf

if __name__ == "__main__":
    np.random.seed(42)
    if len(sys.argv) != 2:    
        print("Usage: python testlearner.py <filename>")    
        sys.exit(1)    
    inf = open(sys.argv[1])
    if sys.argv[1] == "Data/Istanbul.csv":
        data = np.array([list(map(float, s.strip().split(",")[1:])) for s in inf.readlines()[1:]])                                                                                                      
    else:
        data = np.array([list(map(float, [s.strip().split(",")])) for s in inf.readlines()])      
    # compute how much of the data is training and testing    
    train_rows = int(0.6 * data.shape[0])    
    test_rows = data.shape[0] - train_rows    
    np.random.shuffle(data)
    # separate out training and testing data    
    train_x = data[:train_rows, 0:-1]    
    train_y = data[:train_rows, -1]    
    test_x = data[train_rows:, 0:-1]    
    test_y = data[train_rows:, -1]
    
    print(f"{test_x.shape}")    
    print(f"{test_y.shape}")    


    # create a learner and train it

    #baseTest(train_x, train_y, test_x, test_y)
    experiment1(train_x, train_y, test_x, test_y)
    experiment2(train_x, train_y, test_x, test_y)
    experiment3(train_x, train_y, test_x, test_y)
    if (False):
        learner = dt.DTLearner(leaf_size = 1, verbose = False)
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)

    if (False):
        learner = bl.BagLearner(learner = dt.DTLearner, kwargs = {"leaf_size":1}, bags = 20, boost = False, verbose = False)  
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)

    if (False):
        learner = it.InsaneLearner(verbose = False)
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)


