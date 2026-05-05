# Colab Profit Results

Recorded actual Colab simulation results for the current leader candidates.

## Run 2026-05-05

| Leader | Follower | Profit | Execution Time |
| --- | --- | ---: | ---: |
| BayesianLeaderUnbound | MK1 | 28741.610793 | 0.051801 sec |
| BayesianLeaderUnbound | MK2 | 31531.078030 | 0.078597 sec |
| BayesianLeaderBound | MK3 | 15947.892884 | 0.054755 sec |
| RLSLeaderUnbound | MK1 | 28563.776457 | 0.047586 sec |
| RLSLeaderUnbound | MK2 | 31425.743139 | 0.050350 sec |
| RLSLeaderBound | MK3 | 15934.411493 | 0.050332 sec |
| ThompsonBayesianLeaderUnbound | MK1 | 28550.378993 | 0.062982 sec |
| ThompsonBayesianLeaderUnbound | MK2 | 31587.675645 | 0.057144 sec |
| ThompsonBayesianLeaderBound | MK3 | 16017.891064 | 0.086706 sec |
| AdaptiveProbeLeaderUnbound | MK1 | 28580.951903 | 0.053433 sec |
| AdaptiveProbeLeaderUnbound | MK2 | 31590.219681 | 0.054128 sec |
| AdaptiveProbeLeaderBound | MK3 | 15978.501016 | 0.064181 sec |
| ProfitBayesianMK1Leader | MK1 | 28794.745854 | 0.070696 sec |
| ProfitBayesianMK2Leader | MK2 | 31588.725765 | 0.069593 sec |
| ProfitBayesianMK3Leader | MK3 | 15979.389461 | 0.066363 sec |
| PBExpMK1Baseline | MK1 | 28794.745854 | 0.070903 sec |
| PBExpMK1TinyProbe | MK1 | 28838.052755 | 0.070527 sec |
| PBExpMK1NoLowProbe | MK1 | 28833.884067 | 0.076891 sec |
| PBExpMK1FastExploit | MK1 | 28835.709964 | 0.108611 sec |
| PBExpMK2Cap26Probe4 | MK2 | 31585.598741 | 0.066472 sec |
| PBExpMK2Cap28Probe5 | MK2 | 31568.053769 | 0.072315 sec |
| PBExpMK2Cap26Probe3Low | MK2 | 31601.666129 | 0.117128 sec |
| PBExpMK3Baseline | MK3 | 16027.082976 | 0.123324 sec |
| PBExpMK3TinyProbe | MK3 | 16031.622471 | 0.073530 sec |
| PBExpMK3NoLowProbe | MK3 | 16029.928147 | 0.078803 sec |
| PBExpMK3TightSearch | MK3 | 16031.734943 | 0.074453 sec |
| PB2MK1Tiny025 | MK1 | 28845.453687 | 0.073702 sec |
| PB2MK2Cap25Probe3Low | MK2 | 31601.666129 | not recorded |
| PB2MK2Cap27Probe3Low | MK2 | 31601.666129 | not recorded |
| PB2MK2Cap26Gate30 | MK2 | 31601.666129 | not recorded |
| PB2MK2Cap26Gate40 | MK2 | 31601.666129 | not recorded |
| RollingCVOLSMK1Leader | MK1 | 28935.517912 | 0.143159 sec |
| RollingCVOLSMK2Leader | MK2 | 31244.697342 | 0.138190 sec |
| RollingCVOLSMK3Leader | MK3 | 16027.635588 | 0.210557 sec |

## Totals

| Approach | MK1 | MK2 | MK3 | Total Profit | Total Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bayesian | 28741.610793 | 31531.078030 | 15947.892884 | 76220.581707 | 0.185153 sec |
| Profit Bayesian | 28794.745854 | 31588.725765 | 15979.389461 | 76362.861080 | 0.206652 sec |
| Thompson Bayesian | 28550.378993 | 31587.675645 | 16017.891064 | 76155.945702 | 0.206832 sec |
| Adaptive Probe | 28580.951903 | 31590.219681 | 15978.501016 | 76149.672600 | 0.171742 sec |
| RLS | 28563.776457 | 31425.743139 | 15934.411493 | 75923.931089 | 0.148268 sec |
| Profit Bayesian Experiments Best | 28838.052755 | 31601.666129 | 16031.734943 | 76471.453827 | 0.262108 sec |
| Profit Bayesian Experiments 2 Best | 28845.453687 | 31601.666129 | 16031.734943 | 76478.854759 | partial |
| Rolling CV OLS | 28935.517912 | 31244.697342 | 16027.635588 | 76207.850842 | 0.491906 sec |
| Best Known Portfolio | 28935.517912 | 31601.666129 | 16031.734943 | 76568.918984 | partial |

## Current Ranking

1. Best Known Portfolio: 76568.918984
2. Profit Bayesian Experiments 2 Best: 76478.854759
3. Profit Bayesian Experiments Best: 76471.453827
4. Profit Bayesian: 76362.861080
5. Bayesian: 76220.581707
6. Rolling CV OLS: 76207.850842
7. Thompson Bayesian: 76155.945702
8. Adaptive Probe: 76149.672600
9. RLS: 75923.931089

## Notes

- Best Known Portfolio is currently best overall on actual Colab results.
- Profit Bayesian improves on original Bayesian by 142.279373 total profit.
- Best tested experiment combination improves on original Bayesian by 250.872120 total profit.
- Best tested experiment combination is PBExpMK1TinyProbe, PBExpMK2Cap26Probe3Low, and PBExpMK3TightSearch.
- Best tested experiment 2 combination improves on original Bayesian by 258.273052 total profit.
- Best tested experiment 2 combination is PB2MK1Tiny025, any of the tied MK2 plateau variants, and PBExpMK3TightSearch.
- RollingCVOLSMK1Leader is currently best on MK1.
- PBExpMK2Cap26Probe3Low is currently best on MK2.
- PBExpMK3TightSearch is currently best on MK3.
- Rolling CV OLS is strong on MK1 but weak on MK2 in this implementation.
- Daily results may be useful next for tuning around the three current winners.
