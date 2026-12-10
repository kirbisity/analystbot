  
import numpy as np

class RTLearner(object):    

    def __init__(self, leaf_size=1, verbose=False):    
        self.leaf_size = leaf_size
        self.verbose = verbose
        self.tree = None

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
        data = np.concatenate((data_x, data_y.reshape(-1, 1)), axis=1)
        self.tree = self.build_tree(data)

    def build_tree(self, data):

        if data.shape[0] <= self.leaf_size:
            return np.array([[-1, np.mean(data[:, -1]), np.nan, np.nan]])

        if np.all(data[:, -1] == data[0, -1]):
            return np.array([[-1, data[0, -1], np.nan, np.nan]])

        i = np.random.randint(data.shape[1] - 1)
        split_val = np.median(data[:, i])
        
        lhs = data[data[:, i] <= split_val]
        rhs = data[data[:, i] > split_val]

        if lhs.shape[0] == 0 or rhs.shape[0] == 0:
            return np.array([[-1, np.mean(data[:, -1]), np.nan, np.nan]])

        lhs_tree = self.build_tree(lhs)
        rhs_tree = self.build_tree(rhs)

        root = np.array([[
            i,
            split_val, 1,
            lhs_tree.shape[0] + 1]])
        return np.vstack((root, lhs_tree, rhs_tree))

    def query(self, points):    
        """    
        Estimate a set of test points given the model we built.    

        :param points: A numpy array with each row corresponding to a specific query.    
        :type points: numpy.ndarray    
        :return: The predicted result of the input data according to the trained model    
        :rtype: numpy.ndarray    
        """    
        predictions = np.apply_along_axis(self.query_point, 1, points)
        return predictions

    def query_point(self, point):
        node = 0
        while self.tree[node, 0] != -1:
            i = int(self.tree[node, 0])
            if point[i] <= self.tree[node, 1]:
                node += int(self.tree[node, 2])
            else:
                node += int(self.tree[node, 3])

        return self.tree[node, 1]
