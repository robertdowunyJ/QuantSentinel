import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # 화면 팝업 없이 파일로 저장 (에러 방지)
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

class MLStrategy:
    def __init__(self, df, balance=10000):
        self.df = df.copy()
        self.balance = balance
        self.initial_balance = balance
        self.position = 0
        self.trades = []
        self.model = None
        self.equity_history = [] # [NEW] 매일 자산 변화 기록용

        # 결과 저장 폴더 확인
        if not os.path.exists("results"):
            os.makedirs("results")

    def add_technical_indicators(self):
        """[특성 공학] ML 학습용 보조지표 생성"""
        df = self.df
        
        # 1. 이평선 괴리율
        df['dist_ema20'] = df['close'] / df['ema20'] - 1
        df['dist_ema60'] = df['close'] / df['ema60'] - 1
        df['dist_ema200'] = df['close'] / df['ema200'] - 1

        # 2. 볼린저 밴드
        df['ma20'] = df['close'].rolling(window=20).mean()
        df['std20'] = df['close'].rolling(window=20).std()
        df['upper_band'] = df['ma20'] + (df['std20'] * 2)
        df['lower_band'] = df['ma20'] - (df['std20'] * 2)
        df['bb_position'] = (df['close'] - df['lower_band']) / (df['upper_band'] - df['lower_band'])

        # 3. 모멘텀
        df['pct_change'] = df['close'].pct_change()
        df['vol_change'] = df['volume'].pct_change()

        df.dropna(inplace=True)
        return df

    def prepare_data(self):
        """학습 데이터(X)와 정답(y) 준비"""
        df = self.add_technical_indicators()

        feature_cols = [
            'rsi14', 'macd_hist', 'sentiment_index', 'fundamental_score',
            'dist_ema20', 'dist_ema60', 'dist_ema200', 'bb_position',
            'pct_change', 'vol_change'
        ]
        X = df[feature_cols]

        # 정답: 내일 시가 매수 -> 모레 시가 매도 시 수익(>0.2%) 여부
        next_ret = df['open'].shift(-2) / df['open'].shift(-1) - 1
        y = np.where(next_ret > 0.002, 1, 0)
        
        # 길이 맞추기
        X = X.iloc[:-2]
        y = y[:-2]
        
        return X, y, feature_cols

    def train_and_backtest(self):
        print("🤖 [ML Pro] 모델 학습 및 자산 곡선 시각화 시작...")

        X, y, feature_names = self.prepare_data()

        # 데이터 분할 (과거 80% 학습, 미래 20% 테스트)
        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y[:split], y[split:]

        # 모델 학습
        self.model = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=-1)
        self.model.fit(X_train, y_train)

        # 정확도 출력
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"✅ 모델 예측 정확도: {acc*100:.2f}%")
        
        # 중요 변수 출력
        importances = pd.Series(self.model.feature_importances_, index=feature_names).sort_values(ascending=False)
        print("\n📊 AI 중요 지표 TOP 5:")
        print(importances.head(5))
        print("-" * 50)

        # === 백테스팅 ===
        test_df = self.df.iloc[split:].copy()
        probs = self.model.predict_proba(X_test)[:, 1] 

        for i in range(len(test_df) - 2):
            idx = test_df.index[i]
            current_close = test_df.iloc[i]['close'] # 현재가(평가용)
            next_open = test_df.iloc[i+1]['open']    # 다음날 시가(거래용)
            
            # 1. 자산 평가 (Equity Calculation)
            # 현금 + (보유코인 * 현재가)
            current_equity = self.balance
            if self.position > 0:
                current_equity = self.position * current_close
            
            self.equity_history.append({'date': idx, 'equity': current_equity})

            # 2. 매매 로직
            buy_prob = probs[i]

            # 매수: 확신 55% 이상 + 현금 보유
            if self.position == 0 and buy_prob > 0.55:
                amount = self.balance / next_open
                commission = self.balance * 0.001
                self.balance = 0
                self.position = amount
                self.trades.append({'type': 'BUY', 'date': idx, 'price': next_open, 'prob': f"{buy_prob:.2f}"})

            # 매도: 하루 보유 후 청산 (Swing)
            elif self.position > 0:
                val = self.position * next_open
                commission = val * 0.001
                self.balance = val - commission
                self.position = 0
                self.trades.append({'type': 'SELL', 'date': idx, 'price': next_open, 'prob': 'Exit'})

        # 최종 자산
        final_val = self.balance
        if self.position > 0:
            final_val = self.position * test_df.iloc[-1]['close']
            
        # [NEW] 그래프 그리기 호출
        self.plot_equity_curve()

        return final_val, self.trades

    def plot_equity_curve(self):
        """자산 변화 그래프를 그려서 파일로 저장"""
        if not self.equity_history:
            return

        equity_df = pd.DataFrame(self.equity_history)
        equity_df.set_index('date', inplace=True)

        plt.figure(figsize=(12, 6))
        
        # 수익 곡선 (파란색)
        plt.plot(equity_df.index, equity_df['equity'], label='Portfolio Value', color='blue', linewidth=1.5)
        
        # 기준선 (초기 자본금, 빨간 점선)
        plt.axhline(y=self.initial_balance, color='r', linestyle='--', label='Initial Balance')
        
        plt.title('AI Bot Equity Curve (Backtest Result)', fontsize=15)
        plt.xlabel('Date')
        plt.ylabel('Balance ($)')
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)

        # 파일 저장
        save_path = "results/equity_curve.png"
        plt.savefig(save_path)
        plt.close()
        print(f"\n📈 수익 곡선 그래프 저장 완료: {save_path}")

if __name__ == "__main__":
    from data_loader import DataLoader
    loader = DataLoader()
    df = loader.load_data()
    
    bot = MLStrategy(df)
    res, trades = bot.train_and_backtest()
    
    profit_pct = ((res - 10000) / 10000) * 100
    print(f"💰 최종 자산 (Test 기간): ${res:,.2f}")
    print(f"📈 수익률: {profit_pct:.2f}%")
    print(f"🔄 거래 횟수: {len(trades)}회")