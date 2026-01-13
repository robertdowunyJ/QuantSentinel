import pandas as pd
import numpy as np

class Strategy:
    def __init__(self, df, balance=10000):
        self.df = df
        self.balance = balance
        self.initial_balance = balance
        self.position = 0
        self.avg_buy_price = 0 # 평단가
        self.trades = []

    def run_backtest(self):
        print("⚔️ [Upgraded] 추세 필터 + 손절매 전략 실행...")
        
        # === [중요] 리스크 관리 설정 ===
        STOP_LOSS_PCT = 0.07    # -7% 도달 시 칼손절 (손실 제한)
        TAKE_PROFIT_PCT = 0.15  # +15% 도달 시 익절 (수익 확정)
        
        # === 전략 파라미터 ===
        RSI_BUY = 40
        SENTIMENT_BUY = -10
        
        for i in range(len(self.df) - 1):
            current_date = self.df.index[i]
            row = self.df.iloc[i]
            current_price = row['close']
            next_open = self.df.iloc[i+1]['open'] # 실제 거래는 다음날 시가

            # 데이터 추출
            sent = row['sentiment_index']
            rsi = row['rsi14']
            ema200 = row['ema200'] # 장기 추세선

            # 데이터 결측 확인
            if pd.isna(ema200) or pd.isna(rsi):
                continue

            # ==================================
            # 1. 보유 중일 때 (매도 조건 체크)
            # ==================================
            if self.position > 0:
                # 수익률 계산
                profit_rate = (current_price - self.avg_buy_price) / self.avg_buy_price

                # A. 손절매 (Stop Loss): -7% 손실이면 탈출
                if profit_rate <= -STOP_LOSS_PCT:
                    self._sell(next_open, current_date, f"Stop Loss ({profit_rate*100:.2f}%)")
                    continue

                # B. 익절 (Take Profit): +15% 수익이면 확정
                if profit_rate >= TAKE_PROFIT_PCT:
                    self._sell(next_open, current_date, f"Take Profit ({profit_rate*100:.2f}%)")
                    continue
                
                # C. 기술적 매도: 너무 과열됐을 때 (RSI > 75)
                if rsi > 75:
                    self._sell(next_open, current_date, f"Overbought RSI:{rsi:.1f}")

            # ==================================
            # 2. 미보유 중일 때 (매수 조건 체크)
            # ==================================
            else:
                # [핵심 필터] "상승장(Bull Market)"에서만 눌림목 매수
                # 가격이 200일선 위에 있어야 함. (떨어지는 칼날 방지)
                is_bull_market = current_price > ema200

                if is_bull_market:
                    # 상승장인데 + 심리가 안 좋고 + RSI가 낮을 때 (일시적 하락) -> 매수 기회!
                    if sent < SENTIMENT_BUY and rsi < RSI_BUY:
                        self._buy(next_open, current_date, f"Trend Buy (Sent:{sent:.1f}, RSI:{rsi:.1f})")
        
        # [누락되었던 부분] 최종 결과 반환
        final_value = self.balance
        if self.position > 0:
            final_value = self.position * self.df.iloc[-1]['close']
            
        return final_value, self.trades

    def _buy(self, price, date, reason):
        amount = self.balance / price
        commission = self.balance * 0.001 # 수수료 0.1%
        self.position = amount
        self.balance = 0
        self.avg_buy_price = price
        self.trades.append({'type': 'BUY', 'date': date, 'price': price, 'reason': reason})

    def _sell(self, price, date, reason):
        val = self.position * price
        commission = val * 0.001
        self.balance = val - commission
        profit = (self.balance - self.initial_balance) # 현재까지 누적 손익
        self.position = 0
        self.avg_buy_price = 0
        self.trades.append({'type': 'SELL', 'date': date, 'price': price, 'reason': reason})

if __name__ == "__main__":
    from data_loader import DataLoader
    loader = DataLoader()
    df = loader.load_data()
    
    bot = Strategy(df)
    res, trades = bot.run_backtest() # 이제 여기서 정상적으로 값을 받습니다!
    
    # 수익률 출력
    profit_pct = ((res - 10000) / 10000) * 100
    print("-" * 50)
    print(f"💰 최종 자산: ${res:,.2f}")
    print(f"📈 수익률: {profit_pct:.2f}%")
    print(f"🔄 총 거래 횟수: {len(trades)}회")
    print("-" * 50)
    if len(trades) > 0:
        print(pd.DataFrame(trades).tail())