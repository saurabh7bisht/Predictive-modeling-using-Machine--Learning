import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# 1. Generate Synthetic Weather Data (100 days of records)
X, y = make_classification(n_samples=100, n_features=2, n_informative=2, 
                           n_redundant=0, random_state=42)
df = pd.DataFrame(X, columns=['Temperature_C', 'Humidity_Pct'])
df['Rain_Tomorrow'] = y

# 2. Split Data into Train and Test Sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    df[['Temperature_C', 'Humidity_Pct']], df['Rain_Tomorrow'], 
    test_size=0.2, random_state=42
)

# 3. Train a Decision Tree Classifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 4. Make Predictions and Calculate Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Training Complete! Testing Accuracy: {accuracy * 100:.2f}%")

# 5. Create and Save Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Rain', 'Rain'])

plt.figure(figsize=(6, 6))
disp.plot(cmap='Blues')
plt.title('Task 2: Model Performance Confusion Matrix')
plt.savefig('confusion_matrix.png')
print("Performance visualization saved as 'confusion_matrix.png'.")