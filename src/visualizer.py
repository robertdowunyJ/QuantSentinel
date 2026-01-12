import matplotlib
matplotlib.use('Agg') # 화면 팝업 끄기

import mplfinance as mpf
import pandas as pd
import os

class Visualizer:
    def __init__(self, df):
        self.df = df
        self.result_dir = "results"
        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir)

    def plot_analysis(self, n_days=100, filename='chart_analysis.png'):
        subset = self.df.tail(n_days).copy()
        
        # 기준선용 0 데이터
        subset['zero_line'] = 0

        # 1. 스타일 설정 (y_on_right=True로 오른쪽 축 강제)
        mc = mpf.make_marketcolors(up='red', down='blue', inherit=True)
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle=':', y_on_right=True)

        # 2. 보조 차트 설정
        # secondary_y=False : 왼쪽 축을 절대 쓰지 않겠다(강제 통일)
        apds = [
            # Panel 2: 펀더멘탈
            mpf.make_addplot(subset['fundamental_score'], panel=2, color='#FFA500', ylabel='Fund', width=1.5, secondary_y=False),
            mpf.make_addplot(subset['zero_line'], panel=2, color='gray', linestyle='--', width=0.8, secondary_y=False),
            
            # Panel 3: 심리
            mpf.make_addplot(subset['sentiment_index'], panel=3, color='#800080', ylabel='Sent', width=1.5, secondary_y=False),
            mpf.make_addplot(subset['zero_line'], panel=3, color='gray', linestyle='--', width=0.8, secondary_y=False),
        ]

        save_path = os.path.join(self.result_dir, filename)
        print(f"📊 차트 생성 중... ({n_days}일 데이터)")
        
        # 3. 차트 그리기
        mpf.plot(
            subset, 
            type='candle', 
            volume=True, 
            addplot=apds, 
            style=s, 
            title=f"QuantSentinel Analysis (Last {n_days} Days)",
            panel_ratios=(5, 1, 2, 2), 
            figscale=1.5,
            ylabel='Price ($)', # 메인 차트 라벨 명시
            savefig=save_path
        )
        print(f"✅ 차트 저장 완료: {save_path}")

if __name__ == "__main__":
    from data_loader import DataLoader
    loader = DataLoader()
    df = loader.load_data()
    viz = Visualizer(df)
    viz.plot_analysis(n_days=2800)