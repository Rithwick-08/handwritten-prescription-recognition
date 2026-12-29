# Final System Evaluation Report

## 1. Text-Line Segmentation Comparison (Validation, n=15)
| Metric | v1 Baseline | v2 Improved | Target |
|---|---:|---:|---:|
| Total Detected Boxes | 398 | **185** | 145 ref lines |
| Boxes / Ref Line Ratio | 2.74× | **1.28×** | 1.00× |
| Tiny Noise Boxes (<60px or <18px) | 106 | **22** | 0 |
| Over-segmentation Reduction | — | **53.5%** | Higher better |

## 2. TrOCR Recognition Metrics: v1 vs v2 Segmentation (Validation, n=15)
| Metric | v1 Baseline | v2 Improved |
|---|---:|---:|
| Strict CER (Whole Page) | 2.0859 | **0.9305** |
| Strict WER (Whole Page) | 2.2593 | **1.1085** |
| Line-Matched CER | 0.6643 | **0.7825** |
| Line-Matched WER | — | **0.9898** |
| Mean OCR Confidence | 0.5391 | **0.519** |

## 3. NLP Information Extraction Performance
| Source | Med P | Med R | Med F1 | Dosage Acc | Freq Acc | Duration Acc |
|---|---:|---:|---:|---:|---:|---:|
| Clean Transcriptions (all 95) | 0.8314 | 0.9021 | **0.8653** | 0.6012 | 0.6178 | 0.6867 |
| Clean Transcriptions (val+test 29) | 0.8 | 0.8358 | **0.8175** | 0.7111 | 0.7692 | 0.85 |
| End-to-End OCR v2 (val 15) | 0.8333 | 0.1724 | **0.2857** | 0.4 | 0.2 | 0.5 |
| End-to-End OCR v1 (val+test 29) | 0.5185 | 0.209 | **0.2979** | 0.4 | 0.2308 | 0.8571 |

## 4. Custom Medicine Database Coverage
Database entries: **146** medicines.
| Split | Total | Verified | Needs Review | Unverified | Verified % | Verified+Review % |
|---|---:|---:|---:|---:|---:|---:|
| train | 168 | 165 | 3 | 0 | 98.2% | 100.0% |
| val | 29 | 25 | 2 | 2 | 86.2% | 93.1% |
| test | 38 | 30 | 6 | 2 | 78.9% | 94.7% |

## 5. Confidence-Based Error Detection & Completeness
- Pearson correlation (mean OCR confidence vs line-matched CER): **-0.5331**
- Lines flagged for low confidence (< 0.65): **126 / 185 (68.1%)**
- Mean completeness score (clean transcriptions): **58.92%**
- Mean completeness score (OCR v2 val): **13.73%**