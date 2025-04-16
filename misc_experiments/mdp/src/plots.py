import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def figName(raw):
    return '_'.join(raw.split())


def save_grid_values_heat_map(data, label, size):
    plt.figure()
    data = np.around(np.array(data).reshape(size), 2)
    df = pd.DataFrame(data=data)
    sns.heatmap(df, annot=True, fmt='.2f').set_title(label)
    plt.savefig(f"output/{figName(label)}")
    plt.clf()
    plt.close()


def save_grid_values_actions(data, annot, label, size):
    plt.figure()
    data = np.around(np.array(data).reshape(size), 2)
    df = pd.DataFrame(data=data)
    acts = ['<', 'v', '>', '^']
    annot = [acts[int(i)] for i in list(annot.values())]
    annot = np.array(annot).reshape(size)

    sns.heatmap(df, annot=annot, fmt='s').set_title(label)
    plt.savefig(f"output/{figName(label)}")
    plt.clf()
    plt.close()


def save_blackjack_heatmap(data, annot, label):
    plt.figure()
    size=(29,10)
    data = np.around(np.array(data).reshape(size), 2)
    df = pd.DataFrame(data=data)
    acts = ["S", "H"]
    annot = [acts[int(i)] for i in list(annot.values())]
    annot = np.array(annot).reshape(size)

    sns.heatmap(df, annot=annot, fmt='s').set_title(label)
    plt.savefig(f"output/{figName(label)}")
    plt.clf()
    plt.close()


def save_mean_value_iteration_graph(mins, maxs, means, label):
    plt.figure()
    iterations = range(len(means))
    plt.figure(figsize=(10, 5))
    plt.plot(iterations, means, marker=None, linestyle='-', color='cornflowerblue')
    plt.plot(iterations, mins, marker=None, linestyle='-', color='r', label='Min Values')
    plt.plot(iterations, maxs, marker=None, linestyle='-', color='b', label='Max Values')
    plt.plot(iterations, means, marker=None, linestyle='-', color='g', label='Mean Values')
    plt.title(f'{label}')
    plt.xlabel('Number of Iterations')
    plt.ylabel('Mean Value')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"output/{figName(label)}")
    plt.clf()
    plt.close()
