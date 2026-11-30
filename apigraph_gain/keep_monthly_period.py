"""업무 1 KEEP 실험: 재학습하지 않은 모델의 2015년 월별 성능을 계산한다.

목적: RETRAIN과 비교해 G_real을 만들 때 쓰는 KEEP 쪽 값을 준비한다.

기능:
- 모델: PAPE와 같은 2012 학습 XGBoost를 불러온다. 학습은 하지 않는다.
- 판정: 2015년 앱을 채점해 점수 > 0.5이면 악성으로 판정한다.
- 계산: 월별 TP·FP·FN·TN, Loss(FN + FP), Accuracy, F1, Recall을 계산한다.
- 검산: 12개월 값이 PAPE actual_* 값과 모두 같을 때만 CSV로 저장한다.

사용: python -I keep_monthly.py <test.npz> <model.json> <monthly_comparison.csv> <출력 csv> <year>
"""
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

sys.stdout.reconfigure(encoding='utf-8')
TEST_NPZ, PAPE_CSV, OUT, PERIOD = sys.argv[1:6]

START_YEAR = 2016
END_YEAR = 2018

model_names = [None] * (12 * (END_YEAR - START_YEAR + 1))
for i in range(12 * (END_YEAR - START_YEAR + 1)):
    model_id = int(PERIOD) * (i // int(PERIOD))
    model_name = f'./model/model_{START_YEAR + model_id // 12}-{model_id % 12 + 1:02d}.json'
    model_names[i] = model_name

rows = []
for year in range(START_YEAR, END_YEAR + 1):
    with np.load(TEST_NPZ, allow_pickle=False) as z:
        t = z['timestamp']
        ix = np.flatnonzero(np.char.startswith(t, str(year)))
        x, y, month = z['feature'][ix].astype(np.float32), z['binary_label'][ix].astype(int), t[ix]

    for mid, m in enumerate(sorted(set(month[month >= str(year)+'-01']))):

        eval_mask = month == m

        booster = xgb.Booster()
        booster.load_model(model_names[mid + (year - START_YEAR) * 12])
        pred = (booster.predict(xgb.DMatrix(x[eval_mask])) > 0.5).astype(int)

        a, p = y[eval_mask], pred
        tp, fp = int(((a == 1) & (p == 1)).sum()), int(((a == 0) & (p == 1)).sum())
        fn, tn = int(((a == 1) & (p == 0)).sum()), int(((a == 0) & (p == 0)).sum())
        assert tp + fp + fn + tn == len(a), '혼동행렬 합이 앱 수와 다름'
        rows.append({'month': str(m), 'n_apps': len(a), 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                         'loss': fn + fp, 'loss_per_app': (fn + fp) / len(a), 'accuracy': (tp + tn) / len(a),
                         'f1': 2 * tp / (2 * tp + fp + fn), 'recall': tp / (tp + fn)})

keep = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
keep.to_csv(OUT+PERIOD+'.csv', index=False, encoding='utf-8-sig')
