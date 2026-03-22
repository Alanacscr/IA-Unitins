import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ======================
# DATASET
# ======================
iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

# ======================
# NORMALIZAÇÃO
# ======================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ======================
# DIVISÃO
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# ======================
# FUNÇÃO PARA TREINAR MODELO
# ======================
def treinar_modelo(modelo, nome_modelo):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(modelo.parameters(), lr=0.01)

    losses = []

    # TREINO
    for epoch in range(100):
        modelo.train()

        output = modelo(X_train)
        loss = criterion(output, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    # SALVAR GRÁFICO LOSS
    plt.plot(losses)
    plt.title(f"Loss - {nome_modelo}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(f"{nome_modelo}_loss.png")
    plt.close()

    # TESTE
    modelo.eval()
    with torch.no_grad():
        pred = modelo(X_test)
        _, predicted = torch.max(pred, 1)

    y_pred = predicted.numpy()
    y_true = y_test.numpy()

    acc = accuracy_score(y_true, y_pred)

    print(f"\n===== {nome_modelo} =====")
    print("Acurácia:", acc)
    print(classification_report(y_true, y_pred, target_names=target_names))

    # MATRIZ DE CONFUSÃO
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(f"Matriz - {nome_modelo}")
    plt.savefig(f"{nome_modelo}_matriz.png")
    plt.close()

    return acc


# ======================
# MODELO 1 (PEQUENO)
# ======================
class MLP1(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 10),
            nn.ReLU(),
            nn.Linear(10, 3)
        )

    def forward(self, x):
        return self.model(x)


# ======================
# MODELO 2 (MÉDIO)
# ======================
class MLP2(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 20),
            nn.ReLU(),
            nn.Linear(20, 15),
            nn.ReLU(),
            nn.Linear(15, 3)
        )

    def forward(self, x):
        return self.model(x)


# ======================
# MODELO 3 (GRANDE)
# ======================
class MLP3(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 50),
            nn.ReLU(),
            nn.Linear(50, 30),
            nn.ReLU(),
            nn.Linear(30, 15),
            nn.ReLU(),
            nn.Linear(15, 3)
        )

    def forward(self, x):
        return self.model(x)


# ======================
# EXECUÇÃO DOS 3 MODELOS
# ======================
acc1 = treinar_modelo(MLP1(), "modelo_1")
acc2 = treinar_modelo(MLP2(), "modelo_2")
acc3 = treinar_modelo(MLP3(), "modelo_3")

# ======================
# COMPARAÇÃO FINAL
# ======================
print("\n===== COMPARAÇÃO FINAL =====")
print(f"Modelo 1: {acc1}")
print(f"Modelo 2: {acc2}")
print(f"Modelo 3: {acc3}")