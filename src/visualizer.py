import matplotlib
matplotlib.use('Agg') # 화면 팝업 끄기 (에러 방지)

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
        subset = self.df.tail(n_days)

        # 스타일 및 보조 차트 설정
        mc = mpf.make_marketcolors(up='red', down='blue', inherit=True)
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle=':', y_on_right=True)
        apds = [
            mpf.make_addplot(subset['fundamental_score'], panel=2, color='orange', ylabel='Fundamental'),
            mpf.make_addplot(subset['sentiment_index'], panel=3, color='purple', ylabel='Sentiment'),
        ]

        # 저장 경로
        save_path = os.path.join(self.result_dir, filename)

        print(f"📊 차트 생성 중... ({n_days}일 데이터)")
        # 차트 저장
        mpf.plot(
            subset, type='candle', volume=True, addplot=apds, style=s, 
            title=f"Bitcoin Price & AI Analysis (Last {n_days} Days)",
            panel_ratios=(4, 1, 1, 1), figscale=1.5,
            savefig=save_path
        )
        print(f"✅ 차트 저장 완료: {save_path}")

if __name__ == "__main__":
    from data_loader import DataLoader
    
    loader = DataLoader()
    df = loader.load_data()
    
    viz = Visualizer(df)
    viz.plot_analysis(n_days=200)