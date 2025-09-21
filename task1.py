import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

# Load the train and test data
try:
    train_data = pd.read_csv("test_data.txt", sep=':::', header=None, engine='python')
    test_data = pd.read_csv("train_data.txt", sep=':::', header=None, engine='python')
    
    # Renaming the columns to make the dataset more readable
    train_data.columns = ['SI.NO', 'MOVIE', 'MOVIETYPE','SUMMARY']
    test_data.columns = ['SI.NO', 'MOVIE', 'SUMMARY']
    with open("train_data.txt", "r") as file:
        print(file.readlines()[:5])  # Print the first 5 lines

    
    # Displaying the first few rows of train_data
    print(train_data.head())

except Exception as e:
    print(f"Error: {e}")
train_data.info()
test_data.info()
train_data.describe()
test_data.describe()
train_data.isnull().sum()
test_data.isnull().sum()
train_data.count()
train_data.iloc[0:3]
train_data.loc[0]
train_data.shape
test_data.shape
print(train_data.columns)
print(train_data.head()) 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC

# Step 1: Load the data
# Assuming you have 'train_data.txt' with columns ['SI.NO', 'MOVIE', 'MOVIETYPE', 'SUMMARY']
train_data = pd.read_csv("train_data.txt", sep=':::', header=None, engine='python')
train_data.columns = ['SI.NO', 'MOVIE', 'MOVIETYPE', 'SUMMARY']

# Step 2: Preprocessing
# Check for missing values
print(train_data.isnull().sum())

# Handle missing values by removing rows with NaN values in 'MOVIETYPE' or 'SUMMARY'
train_data.dropna(subset=['MOVIETYPE', 'SUMMARY'], inplace=True)

# Step 3: Encode the target labels (Genres)
label_encoder = LabelEncoder()
train_data['Genre'] = label_encoder.fit_transform(train_data['MOVIETYPE'])

# Step 4: Split the data into train and test sets
X = train_data['SUMMARY']  # Features: Movie Plot Summary
y = train_data['Genre']    # Target: Genre (Encoded labels)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Text Vectorization using TF-IDF
# Create a pipeline with TF-IDF vectorizer and Logistic Regression classifier
model = make_pipeline(
    TfidfVectorizer(stop_words='english', max_features=5000),  # TF-IDF Vectorization
    LogisticRegression(max_iter=1000)  # Logistic Regression Classifier
)

# Alternatively, you could use other classifiers like SVC (Support Vector Classifier)
# model = make_pipeline(
#     TfidfVectorizer(stop_words='english', max_features=5000),
#     SVC(kernel='linear')
# )

# Step 6: Train the model
model.fit(X_train, y_train)

# Step 7: Evaluate the model
y_pred = model.predict(X_test)

# Evaluate the performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))

sns.countplot(x="MOVIETYPE", data=train_data)
plt.xlabel('Movie Category')
plt.ylabel('Count')
plt.title('Movie Genre Plot')
plt.xticks(rotation=90)
plt.show()

sns.displot(train_data.MOVIETYPE, kde=True, color="black")
plt.xticks(rotation=98)

plt.figure(figsize = (14,10))
count1=train_data.MOVIETYPE.value_counts()
sns.barplot(x=count1,y=count1.index,orient='h',color='Blue')
plt.xlabel("count")
plt.xlabel("Movie type")
plt.title("Movie Genre plot")
plt.xticks(rotation=90);
plt.show()
