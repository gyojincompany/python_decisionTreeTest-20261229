import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier # 결정트리 분석 모델

from sklearn.metrics import accuracy_score # 정확도 평가

from sklearn.model_selection import GridSearchCV # 최적의 하이퍼 매개변수를 찾아주는 모듈

import seaborn as sns
import matplotlib.pyplot as plt

# 결정 트리 그래프 라이브러리
from sklearn.tree import plot_tree

feature_name_df = pd.read_csv(
    "data/features.txt",
    sep="\s+", # 공백이 1개이상 있으면 열 구분자로 인식
    header=None, # 첫줄에 열이름이 없다라는 표시
    names=["index", "feature_name"],
    # 첫번째 열의 이름은 index, 두번째열의 이름은 feature_name으로 설정
    engine="python"
)
print(feature_name_df)
print(feature_name_df.shape)

# index 열 제거 후 리스트로 저장
feature_name = feature_name_df.iloc[:,1].values.tolist()

print(feature_name)

# print(feature_name[0:5]) # 인덱스 0~4까지 앞에서 5개 feature만 추출

new_feature_name = []
count = {}

for name in feature_name:
    if name in count:
        count[name] += 1
        new_feature_name.append(f"{name}_{count[name]}")
    else:
        count[name] = 0
        new_feature_name.append(name)

# 훈련용과 테스트용 데이터셋을 가져오기
X_train = pd.read_csv(
    "data/train/X_train.txt",
    sep="\s+", names=new_feature_name, engine="python"
)

X_test = pd.read_csv(
    "data/test/X_test.txt",
    sep="\s+", names=new_feature_name, engine="python"
)

Y_train = pd.read_csv(
    "data/train/Y_train.txt",
    sep="\s+", header=None, names=["action"], engine="python"
)

Y_test = pd.read_csv(
    "data/test/Y_test.txt",
    sep="\s+", header=None, names=["action"], engine="python"
)

print("------------------features info-----------------")

print(X_train.info())
print(X_test.info())
print(Y_train.info())
print(Y_test.info())

print(X_train)
print(Y_train["action"].value_counts())

# activity_labels 에서 label만 가져오기
label_name_df = pd.read_csv(
    "data/activity_labels.txt",
    sep="\s+", header=None, names=["index","label"], engine="python"
)

# index 제거 후 리스트로 저장
label_name = label_name_df.iloc[:,1].values.tolist()

print(label_name)

# 결정트리 분류 분석 모델 구축

# 결정트리 분류 분석 모델 생성
dt_HAR = DecisionTreeClassifier(random_state=0)

# 훈련데이터로 결정트리 분류 분석 모델 학습
dt_HAR.fit(X_train, Y_train)

# 테스트데이터로 분류 모델 예측하기
Y_predict = dt_HAR.predict(X_test)

# 정확도 평가
accuracy = accuracy_score(Y_test, Y_predict)
print(accuracy)

print(dt_HAR.get_params()) # 결정트리 분류 분석모델의 사용된 파라미터값 가져오기

# 최적의 하이퍼 매개 변수 찾기
# 최적의 max_depth 값 찾기
params = {
    "max_depth": [8,10,12],
    "min_samples_split": [8,10,16,24]
}

grid_cv = GridSearchCV(dt_HAR, param_grid=params, scoring='accuracy', cv=5, return_train_score=True)
grid_cv.fit(X_train, Y_train)

cv_result_df = pd.DataFrame(grid_cv.cv_results_)
#열 이름 추가
print(cv_result_df[['param_max_depth','param_min_samples_split','mean_test_score','mean_train_score']])

# 결정트리 최적모델을 사용하여 테스트 데이터에 대한 예측
best_dt_HAR = grid_cv.best_estimator_
best_Y_predict = best_dt_HAR.predict(X_test)
best_accuracy = accuracy_score(Y_test, best_Y_predict)

print(best_accuracy)

feature_importance_values = best_dt_HAR.feature_importances_ # 최적화 모델에 사용된 중요한 변수들 가져오기
feature_importance_values_s= pd.Series(feature_importance_values, index=X_train.columns)

feature_top10 = feature_importance_values_s.sort_values(ascending=False)[:10] # 상위 10개만 가져오기

plt.figure(figsize=(20,10))
sns.barplot(x=feature_top10, y=feature_top10.index)
plt.show()

plt.figure(figsize=(60,40))

plot_tree(
    best_dt_HAR,
    feature_names=X_train.columns,
    class_names=label_name,
    filled=True,
    rounded=True,
    fontsize=15,
    # max_depth=8,
)

# 이미지로 저장하기
plt.savefig("decisionTree.png") # 주의:plt.show() 먼저 실행

plt.show()

