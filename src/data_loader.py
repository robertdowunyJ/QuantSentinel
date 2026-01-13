import os
import json
import re
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class DataLoader:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.analyzer = SentimentIntensityAnalyzer() # NLP 분석기

    def _extract_value_from_text(self, text, pattern):
        match = re.search(pattern, text)
        if match:
            return float(match.group(1))
        return 0.0

    def _parse_fundamental(self, report_list):
        if not report_list or not isinstance(report_list, list):
            return 0.0 # 숫자 하나만 반환
        text = report_list[0]
        return self.analyzer.polarity_scores(text)['compound']

    def _parse_sentiment(self, report_list):
        if not report_list or not isinstance(report_list, list):
            return 0.0
        text = report_list[0]
        optimistic = self._extract_value_from_text(text, r"Optimistic:\s*(\d+)%")
        pessimistic = self._extract_value_from_text(text, r"Pessimistic:\s*(\d+)%")
        return optimistic - pessimistic

    def load_data(self):
        all_data = []
        files = sorted([f for f in os.listdir(self.data_dir) if f.endswith(".json")])
        print(f"📂 {len(files)}개의 데이터 파일을 로딩 중... (텍스트 분석 포함)")

        for file in files:
            file_path = os.path.join(self.data_dir, file)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                row = {
                    'timestamp': pd.to_datetime(data['timestamp_utc']),
                    'open': data['price']['open'],
                    'high': data['price']['high'],
                    'low': data['price']['low'],
                    'close': data['price']['close'],
                    'volume': data['volume'],
                }
                
                # [수정됨] ema200 추가!
                ind = data.get('indicators', {})
                row.update({
                    'ema20': ind.get('ema20'), 
                    'ema60': ind.get('ema60'),
                    'ema200': ind.get('ema200'), # 여기가 빠져있었습니다!
                    'rsi14': ind.get('rsi14'), 
                    'macd_hist': ind.get('macd_hist')
                })
                
                reports = data.get('research_reports', {})
                row['fundamental_score'] = self._parse_fundamental(reports.get('fundamental', []))
                row['sentiment_index'] = self._parse_sentiment(reports.get('sentiment', []))
                all_data.append(row)

        df = pd.DataFrame(all_data)
        df.set_index('timestamp', inplace=True)
        df.sort_index(inplace=True)
        df = df.ffill().bfill()
        print("✅ 데이터 로딩 및 분석 완료! (EMA200 포함)")
        return df

if __name__ == "__main__":
    loader = DataLoader()
    df = loader.load_data()
    print(df[['close', 'ema200']].tail()) # 잘 들어갔는지 확인