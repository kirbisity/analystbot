import numpy as np    
import BagLearner as bl
import LinRegLearner as lrl

class InsaneLearner(object):    

    def __init__(self, verbose=False):    
        self.verbose = verbose
        self.learners = [bl.BagLearner(learner=lrl.LinRegLearner, kwargs={}, bags=20, verbose=verbose) for _ in range(20)]

    def author(self):    
        return "anonymous"

    def study_group(self):
        return "anonymous"

    def add_evidence(self, data_x, data_y):    
        for i, learner in enumerate(self.learners):
            learner.add_evidence(data_x, data_y)
            if self.verbose:
                print(f"Trained BagLearner {i+1}/20")

    def query(self, points):    
        predictions = np.array([learner.query(points) for learner in self.learners])
        return np.mean(predictions, axis=0)
