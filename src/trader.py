import ccxt
import pandas as pd
import joblib
import time
import os
from dotenv import load_dotenv

# .env 파일에서 API 키 로드
load_dotenv()

class BinanceTrader:
    def __init__(self):
        # 1. 바이낸스 선물 거래소 연결
        self.exchange = ccxt.binance({
            'apiKey': os.getenv('BINANCE_API_KEY'),
            'secret': os.getenv('BINANCE_SECRET_KEY'),
            'options': {'defaultType': 'future'}, # 선물 거래 설정
            'enableRateLimit': True
        })
        
        # 2. 저장된 AI 모델 불러오기
        print("🧠 AI 모델 로딩 중...")
        self.model = joblib.load("trained_model.pkl")
        self.symbol = "BTC/USDT"
        self.leverage = 5  # 레버리지 2배 설정 (안전하게)

    def set_leverage(self):
        """레버리지 설정"""
        try:
            self.exchange.set_leverage(self.leverage, self.symbol)
            print(f"⚙️ 레버리지 {self.leverage}배 설정 완료")
        except Exception as e:
            print(f"⚠️ 레버리지 설정 오류 (이미 설정되었을 수 있음): {e}")

    def fetch_market_data(self):
        """실시간 데이터 조회 및 지표 계산 (학습 때와 똑같이!)"""
        # 최근 200개 캔들 조회 (1일봉 기준)
        ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe='1d', limit=300)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        
        # === 지표 계산 (ml_strategy.py와 동일해야 함) ===
        # (주의: 실시간 데이터에는 Sentiment 점수가 없으므로, 
        #  여기서는 Sentiment를 0(중립)으로 가정하거나 별도 크롤링이 필요함.
        #  일단 0으로 두고 기술적 지표 위주로 판단하게 함)
        
        df['ema20'] = df['close'].ewm(span=20).mean()
        df['ema60'] = df['close'].ewm(span=60).mean()
        df['ema200'] = df['close'].ewm(span=200).mean()
        
        df['dist_ema20'] = df['close'] / df['ema20'] - 1
        df['dist_ema60'] = df['close'] / df['ema60'] - 1
        df['dist_ema200'] = df['close'] / df['ema200'] - 1
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi14'] = 100 - (100 / (1 + rs))

        # MACD
        exp12 = df['close'].ewm(span=12, adjust=False).mean()
        exp26 = df['close'].ewm(span=26, adjust=False).mean()
        macd = exp12 - exp26
        signal = macd.ewm(span=9, adjust=False).mean()
        df['macd_hist'] = macd - signal

        # Bollinger Bands
        df['ma20'] = df['close'].rolling(window=20).mean()
        df['std20'] = df['close'].rolling(window=20).std()
        df['upper_band'] = df['ma20'] + (df['std20'] * 2)
        df['lower_band'] = df['ma20'] - (df['std20'] * 2)
        df['bb_position'] = (df['close'] - df['lower_band']) / (df['upper_band'] - df['lower_band'])
        
        df['pct_change'] = df['close'].pct_change()
        df['vol_change'] = df['volume'].pct_change()
        
        # 리포트 데이터 (실시간엔 없으므로 중립 처리)
        df['sentiment_index'] = 0.0 
        df['fundamental_score'] = 0.0

        return df.iloc[-1] # 가장 최근 데이터 리턴

    def execute_trade(self):
        """AI 판단 및 매매 실행"""
        self.set_leverage()
        
        # 1. 데이터 준비
        data = self.fetch_market_data()
        
        # Feature 순서 맞추기 (학습 때와 순서가 같아야 함!)
        features = [[
            data['rsi14'], data['macd_hist'], data['sentiment_index'], data['fundamental_score'],
            data['dist_ema20'], data['dist_ema60'], data['dist_ema200'], data['bb_position'],
            data['pct_change'], data['vol_change']
        ]]
        
        # 2. AI 예측
        prob = self.model.predict_proba(features)[0][1] # 상승 확률
        print(f"🤖 AI 분석 결과: 상승 확률 {prob*100:.2f}%")

        # 3. 포지션 조회
        balance = self.exchange.fetch_balance()
        usdt_balance = balance['USDT']['free'] # 사용 가능 잔고
        positions = self.exchange.fetch_positions([self.symbol])
        current_pos = [p for p in positions if p['symbol'] == self.symbol][0]
        pos_amt = float(current_pos['info']['positionAmt']) # 현재 포지션 수량 (양수면 롱, 음수면 숏)

        print(f"💰 내 잔고: ${usdt_balance:.2f} | 포지션: {pos_amt} BTC")

        # 4. 매매 결정
        # A. 매수 (롱) 진입: 확률 > 55% AND 포지션 없음
        if prob > 0.55 and pos_amt == 0:
            print("🚀 상승 확률 높음! 롱 포지션 진입 시도...")
            # 잔고의 90% 사용 (레버리지 적용됨)
            amount_usdt = usdt_balance * 0.9 
            price = self.exchange.fetch_ticker(self.symbol)['last']
            amount_btc = (amount_usdt * self.leverage) / price 
            
            # 주문 전송
            self.exchange.create_market_buy_order(self.symbol, amount_btc)
            print("✅ 매수 주문 완료!")

        # B. 청산 (매도): 확률 < 50% AND 포지션 보유 중
        elif prob < 0.50 and pos_amt > 0:
            print("📉 하락 위험! 포지션 정리 시도...")
            self.exchange.create_market_sell_order(self.symbol, abs(pos_amt))
            print("✅ 매도(청산) 주문 완료!")
            
        else:
            print("👀 관망 중... (확실한 신호 대기)")

if __name__ == "__main__":
    bot = BinanceTrader()
    bot.execute_trade()