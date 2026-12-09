# Screen threshold study: ftl-deepfake-bnext-t-cocofake

COCOFake val2014: 200 real/fake pairs, threshold chosen on the tune half (95 pairs) for the highest TPR at FPR <= 5% per frame, results on the test half (105 pairs). Screen: OnePlus Open inner display; images shown 360, 900, 1800 px wide, 3 frames each (1-pixel shifts).

Direct (the authors' preprocessing on the file): AUC 0.822, accuracy at 0.5 71.9%; tuned threshold 0.834: TPR 33.3%, FPR 0.0%.

| capture, preprocessing | threshold | tune TPR / FPR | test K=1 TPR / FPR | test K=2 TPR / FPR | test K=3 TPR / FPR | AUC 360px | AUC 900px | AUC 1800px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| capture 1/3, authors | 0.863 | 24.1% / 4.9% | 34.9% / 3.2% | 21.9% / 0.3% | 16.2% / 0.3% | 0.808 | 0.797 | 0.821 |
| capture 1/3, fit224 | 0.881 | 19.6% / 4.9% | 27.3% / 1.6% | 16.8% / 0.0% | 13.0% / 0.0% | 0.775 | 0.837 | 0.837 |
| capture 1/1.5, authors | 0.869 | 21.8% / 4.9% | 33.3% / 2.9% | 20.0% / 0.6% | 16.2% / 0.0% | 0.767 | 0.820 | 0.841 |
| capture 1/1.5, fit224 | 0.884 | 20.7% / 4.9% | 28.9% / 1.9% | 15.6% / 0.3% | 9.8% / 0.0% | 0.789 | 0.815 | 0.814 |
| capture 1/1, authors **(best)** | 0.857 | 24.6% / 4.9% | 32.4% / 2.9% | 20.6% / 0.3% | 20.6% / 0.3% | 0.797 | 0.806 | 0.817 |
| capture 1/1, fit224 | 0.864 | 24.6% / 4.9% | 29.2% / 2.2% | 18.1% / 0.6% | 18.1% / 0.6% | 0.798 | 0.821 | 0.813 |

App operating point (capture 1/1, authors, K=2 frames in a row; chosen on the tune half: highest K-frame TPR at K-frame FPR <= 5%, then lowest K-frame FPR): every threshold in (0.8406, 0.8410] gives this tune result; recommended (the middle, rounded down): 0.84; tune TPR / FPR 22.1% / 4.9%; test TPR / FPR 25.1% / 0.6% (FPR by size: 360 px 0.0%, 900 px 1.0%, 1800 px 1.0%).
