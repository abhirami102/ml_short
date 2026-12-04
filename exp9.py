import time
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load dataset
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
X, y = X[:20000].astype('float32') / 255, y[:20000].astype(int)

print("Total samples:", 70000, "\nFeatures:", 784)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Train models
acts = ['logistic', 'relu', 'tanh']
models, times, acc = {}, {}, {}

for a in acts:
    start = time.time()
    m = MLPClassifier(hidden_layer_sizes=(128,), activation=a,
                      solver='adam', max_iter=100, batch_size=128,
                      random_state=42).fit(X_train, y_train)
    models[a] = m
    times[a] = time.time() - start
    acc[a] = accuracy_score(y_test, m.predict(X_test)) * 100
    print(f"\n{a}: Time={times[a]:.2f}s, Iterations={m.n_iter_}, Accuracy={acc[a]:.2f}%")

# Comparison table
print("\nActivation\tTime\tIterations\tAccuracy")
for a in acts:
    print(f"{a}\t\t{times[a]:.2f}\t{models[a].n_iter_}\t\t{acc[a]:.2f}%")

# Accuracy graph
names = ['Sigmoid', 'ReLU', 'Tanh']
plt.bar(names, [acc[a] for a in acts])
plt.ylabel("Classification Accuracy (%)")
plt.title("MNIST Accuracy: Sigmoid vs ReLU vs Tanh")
plt.ylim(80, 100)
for i, a in enumerate(acts):
    plt.text(i, acc[a]+0.2, f"{acc[a]:.2f}%", ha='center')
plt.show()

# Training time graph
plt.bar(names, [times[a] for a in acts])
plt.xlabel("Activation Function")
plt.ylabel("Training Time (seconds)")
plt.title("MNIST Training Time Comparison")
plt.show()

# Convergence graph
for a in acts:
    plt.plot(models[a].loss_curve_, label=a)
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Convergence Comparison")
plt.legend()
plt.grid(True)
plt.show()
