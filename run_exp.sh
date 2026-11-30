#!/bin/bash

START_YEAR=16
END_YEAR=18

echo "Generate loss without retrain"
cd apigraph_gain
for i in $(seq ${START_YEAR} ${END_YEAR}); do
    python3 -I keep_monthly.py data/test.npz model/model.json monthly_comparison.csv results/keep_no_retrain_result_${i}.csv 20${i}
    python3 -I retrain_monthly.py data/ results/retrain_${i}.csv 20${i}
done

echo "Generate loss regularly retrain"
python3 keep_monthly_period.py data/test.npz _ results/keep_period_ 9
python3 keep_monthly_period.py data/test.npz _ results/keep_period_ 12

echo "Generate estimated loss by PAPE"


cd ..
git clone -b feature/modelXGBoost https://github.com/hui-jeong/drone-health-retraining.git
mv drone-health-retraining/ modelXGBoost
mkdir ./modelXGBoost/data
mkdir ./modelXGBoost/data/apigraph
cp ./apigraph_gain/data/* ./modelXGBoost/data/apigraph

git clone -b feature/pape https://github.com/hui-jeong/drone-health-retraining.git
mv drone-health-retraining/ pape
mkdir ./pape/outputs
mkdir ./pape/outputs/apigraph

cp ./config/common.py ./modelXGBoost/src/drone_health_retraining/apigraph/common.py
cp ./config/common.py ./pape/src/drone_health_retraining/apigraph/common.py

# train xgboost model
for i in $(seq ${START_YEAR} ${END_YEAR}); do
    
    # generate xgboost model
    cd modelXGBoost
    
    echo train xgboost 20${i}
    python scripts/run_xgboost_apigraph.py train --config ../config/apigraph_20${i}.yaml
    echo export xgboost 20${i}
    python scripts/run_xgboost_apigraph.py export --config ../config/apigraph_20${i}.yaml
    folder_name_model=$(ls outputs/apigraph/model_runs | head -n 1)
    folder_name_feature=$(ls outputs/apigraph/feature_exports | head -n 1)
    echo export data for pape
    python3 scripts/run_xgboost_apigraph.py handoff --model-run outputs/apigraph/model_runs/${folder_name_model}/ --export-run outputs/apigraph/feature_exports/${folder_name_feature} --output outputs/apigraph/handoff_${i}

    # generate estimated loss by pape
    cd ../pape
    cp -r ../modelXGBoost/outputs/apigraph/handoff_${i} ./outputs/apigraph/
    python scripts/run_pape_apigraph.py run --config ../config/apigraph_20${i}.yaml --export-run outputs/apigraph/handoff_${i}/
    mv ./outputs/apigraph/pape_validation ../pape_${i}

    cd ..
    rm -r ./modelXGBoost/outputs 
done