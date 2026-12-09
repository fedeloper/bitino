# Screen threshold study: ftl-deepfake-bnext-t-cocofake-unfrozen

COCOFake val2014: 200 real/fake pairs, threshold chosen on the tune half (95 pairs) for the highest TPR at FPR <= 5% per frame, results on the test half (105 pairs). Screen: OnePlus Open inner display; images shown 360, 900, 1800 px wide, 3 frames each (1-pixel shifts).

Direct (the authors' preprocessing on the file): AUC 1.000, accuracy at 0.5 98.6%; tuned threshold 0.036: TPR 100.0%, FPR 1.9%.

| capture, preprocessing | threshold | tune TPR / FPR | test K=1 TPR / FPR | test K=2 TPR / FPR | test K=3 TPR / FPR | AUC 360px | AUC 900px | AUC 1800px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| capture 1/3, authors | 0.766 | 84.0% / 4.9% | 84.4% / 6.0% | 81.3% / 3.5% | 78.4% / 3.2% | 0.799 | 0.997 | 0.999 |
| capture 1/3, fit224 | 0.798 | 91.2% / 4.9% | 88.6% / 6.0% | 86.0% / 4.4% | 84.4% / 3.5% | 0.853 | 1.000 | 1.000 |
| capture 1/1.5, authors | 0.925 | 91.9% / 4.9% | 90.8% / 6.3% | 87.0% / 3.8% | 85.7% / 2.9% | 0.927 | 0.999 | 1.000 |
| capture 1/1.5, fit224 | 0.770 | 98.8% / 4.9% | 98.4% / 6.3% | 97.5% / 3.5% | 96.2% / 2.9% | 0.977 | 0.999 | 1.000 |
| capture 1/1, authors | 0.669 | 99.3% / 4.8% | 99.4% / 4.8% | 98.7% / 3.5% | 98.7% / 3.5% | 0.986 | 0.999 | 0.999 |
| capture 1/1, fit224 **(best)** | 0.104 | 100.0% / 4.9% | 100.0% / 5.4% | 100.0% / 3.8% | 100.0% / 3.8% | 0.998 | 1.000 | 1.000 |

App operating point (capture 1/1, fit224, K=2 frames in a row; chosen on the tune half: highest K-frame TPR at K-frame FPR <= 5%, then lowest K-frame FPR): every threshold in (0.3425, 0.3918] gives this tune result; recommended (the middle, rounded down): 0.36; tune TPR / FPR 100.0% / 2.8%; test TPR / FPR 100.0% / 2.5% (FPR by size: 360 px 6.7%, 900 px 1.0%, 1800 px 0.0%).
