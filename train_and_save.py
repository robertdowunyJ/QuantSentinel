import joblib
from src.data_loader import DataLoader
from src.ml_strategy import MLStrategy

# 1. 데이터 로드
loader = DataLoader()
df = loader.load_data()

# 2. 모델 학습 (기존 코드 재사용)
bot = MLStrategy(df)
print("🧠 모델 학습 중...")
bot.train_and_backtest() # 이 과정에서 self.model이 학습됨

# 3. 모델 파일로 저장
joblib.dump(bot.model, "trained_model.pkl")
print("✅ AI 모델 저장 완료: trained_model.pkl")