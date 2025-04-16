import trainer


# Define the custom fitness function for the classifier feature selection problem
def classifier_fitness(state):
    name = "DecisionTree"
    filename = "data/human_activity_labelled.csv"
    label = "class"
    df = trainer.read_data(filename)
    cols = [c for c in df.columns]
    features = [cols[i] for i, f in enumerate(state) if f]
    accuracy, precision, recall, f1, roc_auc = trainer.train(name, df, features, label)
    return f1
