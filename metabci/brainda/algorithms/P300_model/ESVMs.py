#%%
from sklearn.svm import LinearSVC
from sklearn.ensemble import BaggingClassifier
from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import numpy as np
import pickle
class ESVMs(object): #注意该模型没有加入maxnorm，以后再加入
    def __init__(self):
        super(ESVMs,self).__init__()
        self.clf = BaggingClassifier(estimator=LinearSVC(C = 0.01, class_weight = 'balanced'),
                                        n_estimators=5, random_state=42, n_jobs = -1)
        self.pipe = Pipeline([('z_score', StandardScaler()), ('svms', self.clf) ])

    def fit(self, train_x, train_y):
        '''
        train_x.shape: [n_samples, n_channels, n_times]
        train_y.shape: [n_samples]
        '''
        n_samples, n_channels, n_times = train_x.shape
        train_x = train_x.reshape(n_samples, -1)
        self.pipe.fit(train_x, train_y)
        
        
    def evaluate(self, valid_x, valid_y):
        n_samples, n_channels, n_times = valid_x.shape
        valid_x = valid_x.reshape (n_samples, -1)
        print(valid_x.shape)
        pred_y = self.pipe.predict(valid_x)
        self.report = classification_report(valid_y,pred_y , output_dict=True)
        return self.report

        
    def save_object(self, filename):
        '''
        (n_class, channels, time samples)
        '''
        class para(object):
            def __init__(self, clf, report):
                self.clf    = clf
                self.report = report

        with open(filename, 'wb') as outp:  # Overwrites any existing file.
            pickle.dump(para(self.clf, self.report), outp, pickle.HIGHEST_PROTOCOL)

if __name__ == '__main__':
    model = ESVMs()

