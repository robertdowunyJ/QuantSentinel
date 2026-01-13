import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

class MLTrader:
    def __init__(self, df):
        self.df = df.dropna() # 결측치 제거

    def prepare_features(self):
        """데이터를 AI가 학습할 수 있는 형태(X, y)로 가공"""
        df = self.df.copy()

        # 1. Feature (문제지): AI에게 보여줄 힌트들
        # 심리, 펀더멘탈, RSI, MACD, 그리고 이동평균선 괴리율 등
        df['close_dist_ema20'] = df['close'] / df['ema20'] - 1 # 현재가가 20일선보다 얼마나 위에 있나?
        
        feature_cols = ['sentiment_index', 'fundamental_score', 'rsi14', 'macd_hist', 'close_dist_ema20']
        X = df[feature_cols]

        # 2. Label (정답지): 내일 가격이 올랐는가? (1: 상승, 0: 하락)
        # shift(-1)은 다음날 데이터를 현재 행으로 당겨옴
        y = np.where(df['close'].shift(-1) > df['close'], 1, 0)

        # 마지막 날은 다음날 데이터가 없으므로 제외
        return X.iloc[:-1], y[:-1]

    def train(self):
        print("🤖 머신러닝 모델 학습 시작...")
        X, y = self.prepare_features()

        # 데이터 나누기 (과거 80%로 공부하고, 최근 20%로 시험치기)
        # shuffle=False : 시계열 데이터는 순서가 중요하므로 섞지 않음!
        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y[:split], y[split:]

        # 모델 생성 (Random Forest)
        model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        model.fit(X_train, y_train)

        # 예측 및 평가
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        
        print(f"✅ 모델 정확도: {acc*100:.2f}%")
        print("\n📊 변수 중요도 (어떤 지표가 예측에 중요했나?):")
        importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        print(importances)
        
        return model

if __name__ == "__main__":
    from data_loader import DataLoader
    
    loader = DataLoader()
    df = loader.load_data()
    
    trader = MLTrader(df)
    model = trader.train()