def accuracy(cm):
    return (cm[0,0] + cm[1,1]) / cm.sum()

def precision(cm):
    return cm[1,1] / (cm[0,1] + cm[1,1])

def recall(cm):
    return cm[1,1] / (cm[1,0] + cm[1,1])

def f1_score(cm):
    p = precision(cm)
    r = recall(cm)
    return 2 * p * r / (p + r)
