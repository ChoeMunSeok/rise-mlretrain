# $K_d, K_p$ Constants Analysis

- RCCDA 논문 Appendix 30페이지 참고

## 목표

- RCCDA의 Gain($G^{hat}$) 수식 계산을 위해 필요한 $K_d, K_p$를 동적으로 설정
- $K_d$, $K_p$를 동적으로 설정하기 위한 이론적 근거 마련
- $K_d$, $K_p$ 동적 최적화 수식 검증

## Optimal $K_d$ & $K_p$
- **용어 정리**
    - $t$ : AI 모델의 재학습/추론 등의 시점을 나타내는 표시. 아무 표시가 없는 경우, 현재를 나타냄
    - $t_{-1}$ : AI 모델의 재학습/추론 등의 시점을 나타내는 표시. 아래 첨자로 -1이 붙은 경우, 현재 시점보다 1 타임 윈도우 과거 시점
    - $t_{1}$ : AI 모델의 재학습/추론 등의 시점을 나타내는 표시. 아래 첨자로 1이 붙은 경우, 현재 시점보다 1 타임 윈도우 미래 시점
    - $G$ : $t_{1}$ 시점에 $t$ 시점에 재학습한 모델과 $t_{-n}$(마지막으로 학습한 과거 시점)에 학습한 모델의 loss 차이
    - $G^{hat}$ : $G$를 계산하기 위해서는 미래의 정보를 알고 있어야 하므로 사용이 불가능. 따라서 RCCDA가 사용하기 위해 정립한 $G$ 추정 수식
    

- **Optimal G(t) in RCCDA**
    - $G(t) = f(\theta_{t-1}, \xi_{t+1}) - f(\theta_{t-1} - \eta∇f(\theta_{t-1}, \zeta_t), \xi_t)$
        - $f(\theta_{t-1}, \xi_{t+1}) = loss_{keep}$
        - $f(\theta_{t-1} - \eta∇f(\theta_{t-1}, \zeta_t), \xi_t) = loss_{retrain} =$ $t_{-1}$ 시점에 학습한 모델을 $t_0$ 시점의 데이터 드리프트만큼 가중치를 보정한 모델
        - 그러므로 $G(t) = loss_{keep} - loss_{retrain}$
- **Practical $G^{hat}(t)$ in RCCDA**
    - $G^{hat}(t) = K_p(f (θt−1, ξt) − min_{i∈{0,...,t}} f(θi, ξi))+K_d(f (θ_i, ξ_i)−f(θ_{t−1}, ξ_{t−1}))$
    - $G^{hat} = K_p(loss(t_0) - min(loss)) + K_d(loss(t_0) - loss(t_{-1}))$
- **Optimal $K_d$, $K_p$**
    - Optimal한 경우, 미래 재학습 Loss의 이득을 예측하는 $G^{hat}(t)$와 $G(t)$의 값은 동일해야함
    - 따라서 $K_p(loss(t_0) - min(loss)) + K_d(loss(t_0) - loss(t_{-1}))= G^{hat} = G = loss_{keep} - loss_{retrain}$
    - $K_p(loss(t_0) - min(loss))  = loss_{keep}$
    - $K_d(loss(t_0) - loss(t_{-1})) = -loss_{retrain}$
- $K_p = \frac{loss_{keep}}{(loss(t_0) - min(loss))}$
- $K_d = \frac{-loss_{retrain}}{(loss(t_0) - loss(t_{-1})}$

## 동적 $K_p, K_d$ 추정

- **$K_d$, $K_p$**
    - Optimal $K_d, K_p$를 계산하려면 $loss_{keep, t + 1}$과 $loss_{retrain, t + 1}$을 알고 있어야함
    - 하지만 $t + 1$시점의 Loss는 미래이므로 알 수 없음
    - 따라서 $t$시점까지 계산해온 $G^{hat}$의 평균이 기반으로 $t + 1$ 시점의 $G^{hat}(t + 1)$과 동일하다고 가정
    - 다만 $K_p(t)$의 경우, 최종적으로 $loss_{keep}$을 계산하기 위해서는 $loss_{retrain}$이 요구됨. 하지만 이는 해당 시점에 알 수 없는 값임.
    - 따라서 $loss_{retrain}$의 값을 가장 최근에 측정(추정)한 loss인 $PAPE(t_0)$로 치환하여 사용
    - 이 경우, $loss_{keep} =$  $(Avg$ $G^{hat}$  $= loss_{keep} - loss_{retrain}) + PAPE(t_0)$
    - 이 경우, $loss_{retrain} =$  $-(Avg$ $G^{hat}$  $= loss_{keep} - loss_{retrain}) - PAPE(t_0)$
    - 따라서 $K_p(t) = \frac{Avg G^{hat} + PAPE(t_0)}{PAPE(t_0) - loss_{min}}$
    - 따라서 $K_d(t) = \frac{PAPE(t_0) - Avg G^{hat}}{PAPE(t_0) - loss(t_{-1})}$

## 동적 $K_p, K_d$ 추정 수식 RCCDA 적용 방안
- $K_p, K_d$ 추정 수식에서 입력값이 명확하지 않은 것은 $loss_{min}$과 $AvgG$임
- $loss_{min}$
    - $loss_{min}$의 경우, 현재 가정하는 환경(매년 1월에 정답 label 확정)을 고려하면 원하는 시점에 모델의 정확한 loss를 파악하지 못함
    - 다만 본 연구의 프레임워크에서는 현재 모델의 loss를 PAPE를 통해 추정하므로 $loss_{min}$은 현재 시점까지 추정한 PAPE 값 중 최솟값을 사용하는 것이 합리적.
    - 따라서 $loss_{min}$은 모델의 loss를 PAPE를 이용해 추정한 loss를 $PAPE_t$라고 할 때 min($PAPE_0$ ~ $PAPE_{t-1}$)으로 계산
    - $loss_{min}$ = min($PAPE_0$ ~ $PAPE_{t-1}$)
- $Avg G$
    - 이상적인 G값은 t + 1 시점에 재학습한 모델의 loss와 재학습 하지 않은 모델의 loss 차이
    - 하지만 이는 미래에 대한 정보가 필요하므로 사용이 불가능한 값
    - 따라서 해당 수식에서는 지금까지의 평균 G값을 사용
    - 다만  현재 가정하는 환경(매년 1월에 정답 label 확정)에서는 t 시점에 정확한 G값을 알 수 없음
    - 따라서 본 수식에서는 이미 알고있는 과거의 정확한 G값의 평균을 $Avg G$로 사용
    - Ex) 2017년 5월의 $G^{hat}$을 계산한다고 가정했을 때, 수식에서 사용하는 Avg G값은 2016년 1월 ~ 2016년 12월까지 측정한 실제 G값을 평균을 사용

## Gain estimator 코드
```python
def K_p_fomula(avg_gain, cur_loss, min_loss):
    if (cur_loss - min_loss) != 0:
        return (avg_gain + cur_loss) / (cur_loss - min_loss)
    else:
        return 0 #(avg_gain + cur_loss) / 0.01

def K_d_fomula(avg_gain, cur_loss, prev_loss):
    return (cur_loss - avg_gain) / (cur_loss - prev_loss)


def gain_estimate(cur_loss, min_loss, prev_loss, kp, kd):
    est_loss_keep = kp * (cur_loss - min_loss)
    est_loss_retrain = kd * (cur_loss - prev_loss)
    return est_loss_keep, est_loss_retrain, est_loss_keep + est_loss_retrain
```
### 함수 설명
- k_p_fomula
    - $K_p$를 동적으로 추정하는 함수
    - 입력값
        - avg_gain
            - 과거($t_{-n}$)부터 현재 시점($t$)까지 실제로 측정한 G값의 평균. 
            - Ex) 2018년 6월의 avg_gain은 2015년 1월 ~ 2017년 12월까지 실제로 측정된 G값의 평균(정답이 확정되지 않은 구간은 사용하지 않음). 
            - $G^{hat}$으로 추정한 값이 아니라 실제 $G$만 사용한다는 점을 주의
        - cur_loss
            - 현재 시점($t$)의 loss.
            - 재학습한 이후에 측정한 loss가 아님.
            - PAPE로 추정한 현재 시점의 loss 값($PAPE_t$) 
        - min_loss
            - 해당 프레임워크가 시작($t_0$)하고부터 지금($t$)까지 기록한 전체 loss 중 최솟값
            - 과거부터 지금까지 PAPE로 추정한 loss 중 최솟값 입력
            - $loss_{min}$ = min($PAPE_0$ ~ $PAPE_{t-1}$)
            - Ex) 2015년 1월 ~ 2017년 5월까지 PAPE로 추정한 loss 중에 최솟값이 25라면 2017년 6월의 min_loss는 25 
    - 출력값
        - $K_p$
            - $t$ 시점의 $K_p$ 상수

- k_d_fomula
    - $K_d$를 동적으로 추정하는 함수
    - 입력값
        - avg_gain
            - 과거($t_{-n}$)부터 현재 시점($t$)까지 실제로 측정한 G값의 평균. 
            - Ex) 2018년 6월의 avg_gain은 2015년 1월 ~ 2017년 12월까지 실제로 측정된 G값의 평균(정답이 확정되지 않은 구간은 사용하지 않음). 
            - $G^{hat}$으로 추정한 값이 아니라 실제 $G$만 사용한다는 점을 주의
        - cur_loss
            - 현재 시점($t$)의 loss.
            - 재학습한 이후에 측정한 loss가 아님.
            - PAPE로 추정한 현재 시점의 loss 값($PAPE_t$) 
        - prev_loss
            - 현재($t$)보다 1 타임 윈도우만큼 과거($t_{-1}$)에 PAPE로 추정한 loss
            - Ex) 2015년 5월의 prev_loss는 2015년 4월에 PAPE로 추정한 loss값
    - 출력값
        - $K_d$
            - $t$ 시점의 $K_d$ 상수

- gain_estimate
    - 최종적으로 재학습시 얻을 수 있는 loss 이익을 추정하는 함수
    - 입력값
        - 상기 내용(k_d_fomula/k_p_fomula의 입력값)과 동일
    - 출력값
        - est_loss_keep
            - $k_p$ 상수를 곱해 추정한 재학습 하지 않은 loss값
            - 재학습하지 않은 과거 모델로 $t + 1$ 시점에 예측한 loss값
        - est_loss_retrain
            - $k_d$ 상수를 곱해 추정한 재학습한 loss값
            - $t$시점에 재학습한 모델로 $t + 1$ 시점에 예측한 loss값
        - est_loss_keep + est_loss_retrain = $G^{hat}$
            - 상기의 과정을 거쳐 최종적으로 추정한 $t + 1$ 시점의 G값

## 재현 및 실험 조건
- 폴더 및 코드 설명
    - apigraph_gain
        - data
            - apigraph의 학습/검증/테스트 데이터셋
        - model
            - 매월 학습한 모델의 결과
            - Ex) 2016년 12월에 2016년 11월의 데이터로 학습한 모델 : model_2016-12.json
        - results
            - *.py를 통해 학습/추론/계산한 loss 결과물
        - *.py
            - keep_monthly_period
                - 주기적으로 xgboost 모델을 재학습했을 때의 loss
                - 9개월, 12개월마다 모델을 재학습했을 때의 loss를 측정
                - Ex) 2015년 1월에 모델을 학습했다면, 2015년 12월까지는 1월에 학습한 모델로 추론. 2016년 1월부터는 재학습한 모델 사용
            - keep_monthly
                - 2012년 데이터 전체로 학습하고, 그 이후 한번도 재학습하지 않은 loss
            - retrain_monthly
                - 매달 재학습 했을 때의 loss 측정
    - config
        - PAPE로 loss를 추정하기 위한 config 파일
    - images
        - 실험 결과 이미지 파일
    - pape_16
        - pape로 추정한 월별 loss값.
        - 입력한 apigraph 모델
            - 2014년 데이터로 학습한 모델
        - Source
            - 2015년 1월 ~ 12월
    - pape_17
        - pape로 추정한 월별 loss값.
        - 입력한 apigraph 모델
            - 2015년 데이터로 학습한 모델
        - Source
            - 2016년 1월 ~ 12월
    - pape_18
        - pape로 추정한 월별 loss값.
        - 입력한 apigraph 모델
            - 2016년 데이터로 학습한 모델
        - Source
            - 2017년 1월 ~ 12월
    - K_constants_analysis.ipynb
    - run_exp.sh
        - gain, pape값 측정 자동화 스크립트.
        - 사용 예시
            - ./run_exp.sh

## 동적 $K_p, K_d$ 추정 수식 성능 평가
| ![이미지 1](./images/gain_no_train.png)| ![이미지 2](./images/gain_period_9.png) |  ![이미지 3](./images/gain_period_12.png) |

- $G$와 $G^{hat}$ 오차 비교
    - no_train, 즉 재학습을 주기적으로 하지 않은 경우에는 전반적으로 G값의 경향성은 추종하는 것으로 보임
    - 다만, 재학습 빈도가 증가할수록 $G^{hat}$의 정확도가 저하되는 것을 확인
    - no_train, 재학습을 주기적으로 하지 않은 경우는 $G$값과 $G^{hat}$의 피어슨 상관 계수가 0.63으로 높은 상관 관계를 보임.
    - period_9, 9개월마다 주기적으로 재학습한 경우에는 $G$값과 $G^{hat}$의 피어슨 상관 계수가 0.29, 12개월일 때는 0.42를 보임.
    - 피어슨 상관 계수를 보았을 때, FP의 오차가 FN 오차보다 G값과 상관관계가 높은 것을 확인. PAPE의 성능 개선이 필요하다면, FP의 오차를 우선하는 것이 필요.


| ![이미지 4](./images/gain_corr_no_train.png)| ![이미지 5](./images/gain_corr_period_9.png) |  ![이미지 6](./images/gain_corr_period_12.png) |
## Conclusion
- API graph의 2016 ~ 2018 데이터를 기반으로 Gain 추정 수식 검증
- 검증 결과 $G$와 $G^{hat}$은 각각 0.61 ~ 0.29 사이의 피어슨 상관계수를 보임
- 재학습 빈도가 잦아질수록 $G^{hat}$과 $G$의 상관 관계가 낮아지는 것을 확인. 따라서 재학습 빈도를 최소화하는 것이 중요할 것으로 생각됨.
- 다만 $loss_{keep}$과 $loss_{retrain}$의 합인 $G^{hat}$은 $G^{real}$과 0.18의 피어슨 상관 계수를 보여 각각의 항목보다 낮은 추정 성능을 보임
- 피어슨 상관 계수를 보았을 때, FP의 오차가 FN 오차보다 G값과 상관관계가 높은 것을 확인. PAPE의 성능 개선이 필요하다면, FP의 오차를 우선하는 것이 필요.
- 결과적으로 보았을 때, 본 추정 수식은 약하게 나마 $G^{real}$의 값을 추종하고 있음