# Evaluation Analysis

## Chunk setting: small_200_300
- Num chunks: 20
- Hit Rate: 0.760
- MRR: 0.640
- Precision@5: 0.616
- Avg ROUGE-L: 0.301
- Avg BLEU: 0.098
- Avg CosineSim: 0.536
- Avg Faithfulness proxy: 0.179


## Chunk setting: medium_500_600
- Num chunks: 12
- Hit Rate: 0.880
- MRR: 0.709
- Precision@5: 0.448
- Avg ROUGE-L: 0.296
- Avg BLEU: 0.111
- Avg CosineSim: 0.559
- Avg Faithfulness proxy: 0.189


## Chunk setting: large_800_1000
- Num chunks: 7
- Hit Rate: 0.880
- MRR: 0.768
- Precision@5: 0.376
- Avg ROUGE-L: 0.309
- Avg BLEU: 0.121
- Avg CosineSim: 0.570
- Avg Faithfulness proxy: 0.200


### Recommendation
- Best by MRR: **large_800_1000**
- Best by ROUGE-L: **large_800_1000**


### Notes and common failure modes
- Short chunks sometimes lose wider context -> lower factual accuracy for multi-sentence answers.
- Very large chunks increase retrieval noise (irrelevant sentences) and slow retrieval/embedding.
- Hallucination proxy: when faithfulness_proxy is low but BLEU/ROUGE are non-zero, model may be paraphrasing or adding unsupported info.
