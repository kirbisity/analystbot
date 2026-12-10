import numpy as np    

class BagLearner(object):    

    def __init__(self, learner, kwargs = {"argument1":1, "argument2":2}, bags = 20, boost = False, verbose = False):    
        self.learner = learner
        self.kwargs = kwargs
        self.bags = bags
        self.boost = boost
        self.verbose = verbose
        self.learners = [learner(**kwargs) for _ in range(bags)]

    def author(self):    
        return "anonymous"

    def study_group(self):
        return "anonymous"

    def add_evidence(self, data_x, data_y):    
        """    
        Add training data to learner    

        :param data_x: A set of feature values used to train the learner    
        :type data_x: numpy.ndarray    
        :param data_y: The value we are attempting to predict given the X data    
        :type data_y: numpy.ndarray    
        """    
        n = data_x.shape[0]
        for learner in self.learners:
            indices = np.random.choice(n, n, replace=True)
            learner.add_evidence(data_x[indices], data_y[indices])

    def query(self, points):    
        """    
        Estimate a set of test points given the model we built.    

        :param points: A numpy array with each row corresponding to a specific query.    
        :type points: numpy.ndarray    
        :return: The predicted result of the input data according to the trained model    
        :rtype: numpy.ndarray    
        """    
        predictions = np.array([learner.query(points) for learner in self.learners])
        return np.mean(predictions, axis=0)
