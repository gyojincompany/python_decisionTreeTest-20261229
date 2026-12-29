import numpy as np
import pandas as pd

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
