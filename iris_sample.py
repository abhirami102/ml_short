import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import *

SEED = 42
X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=.2, stratify=y, random_state=SEED)

def score(a, p):
    return accuracy_score(a, p), f1_score(a, p, average='macro')

# 1. Bootstrapping (OOB)
rng = np.random.default_rng(SEED)
n, acc, f1 = len(Xtr), [], []

for _ in range(100):
    s = rng.choice(n, n, replace=True)
    o = np.setdiff1d(np.arange(n), np.unique(s))
    m = DecisionTreeClassifier(max_depth=3, random_state=SEED)
    m.fit(Xtr[s], ytr[s])
    a, f = score(ytr[o], m.predict(Xtr[o]))
    acc.append(a)
    f1.append(f)

boot = [np.mean(acc), np.std(acc), np.mean(f1), np.std(f1)]

# 2. Five-fold cross-validation
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
acc, f1 = [], []

for tr, v in cv.split(Xtr, ytr):
    m = DecisionTreeClassifier(max_depth=3, random_state=SEED)
    m.fit(Xtr[tr], ytr[tr])
    a, f = score(ytr[v], m.predict(Xtr[v]))
    acc.append(a)
    f1.append(f)

cross = [np.mean(acc), np.std(acc), np.mean(f1), np.std(f1)]

t = pd.DataFrame([boot, cross], index=['Bootstrap', '5-fold CV'],
                 columns=['Mean Acc', 'SD Acc', 'Mean F1', 'SD F1'])
print(t.round(4))
t[['Mean Acc', 'Mean F1']].plot(kind='bar', ylim=(0, 1.05))
plt.show()

# 3. Find best tree depth
depths = range(1, 11)
te, ve = [], []

for d in depths:
    a, b = [], []
    for tr, v in cv.split(Xtr, ytr):
        m = DecisionTreeClassifier(max_depth=d, random_state=SEED)
        m.fit(Xtr[tr], ytr[tr])
        a.append(1-m.score(Xtr[tr], ytr[tr]))
        b.append(1-m.score(Xtr[v], ytr[v]))
    te.append(np.mean(a))
    ve.append(np.mean(b))

best = np.argmin(ve) + 1
print("Best depth:", best)
plt.plot(depths, te, 'o-', label='Training')
plt.plot(depths, ve, 's-', label='Validation')
plt.axvline(best, linestyle=':')
plt.xlabel('Depth')
plt.ylabel('Error')
plt.legend()
plt.show()

# 4. Bagging, Boosting and Decision Trees
models = {
    'Tree': DecisionTreeClassifier(random_state=SEED),
    'Bagging': BaggingClassifier(
        estimator=DecisionTreeClassifier(), n_estimators=100,
        random_state=SEED),
    'AdaBoost': AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=100, learning_rate=.5, random_state=SEED),
    'Best Tree': DecisionTreeClassifier(max_depth=best, random_state=SEED)
}

# 5. Evaluate all models
results = []

for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    results.append([name, accuracy_score(yte, p),
                    precision_score(yte, p, average='macro'),
                    recall_score(yte, p, average='macro'),
                    f1_score(yte, p, average='macro')])

r = pd.DataFrame(results, columns=['Model', 'Accuracy',
                                    'Precision', 'Recall', 'F1'])
print(r.round(4))
r.set_index('Model').plot(kind='bar', ylim=(0, 1.08))
plt.ylabel('Score')
plt.tight_layout()
plt.show()
