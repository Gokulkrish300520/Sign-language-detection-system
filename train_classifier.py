import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Load the data
with open(r'D:\\Comp Vision Proj\\Sign Language Detection\\data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = data_dict['data']
labels = np.asarray(data_dict['labels'])

# Find the maximum length of the sequences
max_length = max(len(seq) for seq in data)

# Pad the sequences to have the same length
padded_data = np.zeros((len(data), max_length))
for i, seq in enumerate(data):
    padded_data[i, :len(seq)] = seq

# Split the data into training and test sets
x_train, x_test, y_train, y_test = train_test_split(padded_data, labels, test_size=0.2, shuffle=True, stratify=labels)

# Initialize the model
model = RandomForestClassifier()

# Train the model
model.fit(x_train, y_train)

# Make predictions
y_predict = model.predict(x_test)

# Evaluate the model
score = accuracy_score(y_predict, y_test)
print(f'{score * 100:.2f}% of samples were classified correctly!')

# Save the model
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)