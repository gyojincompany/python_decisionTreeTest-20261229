import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer # 유방암 진단 데이터셋 불러오기
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier # 결정트리 모델 불러오기
from sklearn.metrics import accuracy_score

# k-fold cross validation(교차 검증)
from sklearn.model_selection import cross_val_score

# 결정 트리 그래프 라이브러리
from sklearn.tree import plot_tree

cancer = load_breast_cancer()

X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
Y = cancer.target

print(cancer.target_names)

# 훈련(학습)데이터와 테스트(평가)데이터로 분리
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=10, stratify=Y)

print(X_train.shape)
print(X_test.shape)

# 결정 트리 모델 생성
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=10,
)

model.fit(X_train, Y_train) # 생성된 모델에 학습데이터로 학습시키기

predict = model.predict(X_test) # 생성된 모델에 평가데이터로 예측하기

print(predict)

# 모델의 정확도 평가
accuracy = accuracy_score(Y_test, predict)
print("정확도: ", accuracy)

# k-fold cross validation 평가
cross_score = cross_val_score(
    model,
    X, Y, cv=5,
    scoring='accuracy'
)

print("교차검증 정확도: ",cross_score.mean())

plt.figure(figsize=(20,10))

plot_tree(
    model,
    feature_names=X.columns, # 각 질문에 사용된 변수의 이름
    class_names=cancer.target_names, # 분류될 클래스 이름
    filled=True, # 노드 색상 표시
    rounded=True, # 노드를 둥근 모양으로 표시
    fontsize=10
)

plt.show()