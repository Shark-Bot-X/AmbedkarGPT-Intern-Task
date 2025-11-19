# RAG Evaluation System

A comprehensive evaluation framework for Retrieval-Augmented Generation (RAG) systems that tests different chunking strategies and measures both retrieval and generation quality.

## 📋 Overview

This system evaluates RAG performance across multiple dimensions:
- **Retrieval Metrics**: Hit Rate, Mean Reciprocal Rank (MRR), Precision@K
- **Generation Quality**: ROUGE-L, BLEU, Cosine Similarity
- **Faithfulness**: Measures how grounded generated answers are in retrieved context

## 🚀 Features

- **Multiple Chunking Strategies**: Automatically tests small (200-300), medium (500-600), and large (800-1000) character chunks
- **Comprehensive Metrics**: Evaluates both retrieval accuracy and answer quality
- **Flexible Test Format**: Supports various question types (factual, comparative, conceptual, unanswerable)
- **Detailed Reports**: Generates JSON results and markdown analysis reports

## 📦 Installation

### Prerequisites

```bash
# Python 3.8+
python --version

# Install Ollama and pull Mistral model
# Download from: https://ollama.ai
ollama pull mistral
```

### Dependencies

```bash
pip install numpy scikit-learn rouge-score nltk
pip install langchain langchain-community chromadb
pip install sentence-transformers transformers torch
```

## 📁 Project Structure

```
project/
├── evaluation.py           # Main evaluation script
├── test_dataset.json       # Test questions with ground truth
├── corpus/                 # Your document corpus
│   ├── speech1.txt
│   ├── speech2.txt
│   └── ...
└── eval_outputs/           # Generated results (auto-created)
    ├── test_results.json
    ├── results_analysis.md
    └── test_results_*.json
```

## 📝 Test Dataset Format

Your `test_dataset.json` should follow this structure:

```json
{
    "test_questions": [
        {
            "id": 1,
            "question": "What is the main concept discussed?",
            "ground_truth": "The expected answer text",
            "source_documents": ["document1.txt"],
            "question_type": "factual",
            "answerable": true
        },
        {
            "id": 2,
            "question": "Compare X and Y",
            "ground_truth": "Comparison explanation",
            "source_documents": ["document1.txt", "document2.txt"],
            "question_type": "comparative",
            "answerable": true
        }
    ]
}
```

### Field Descriptions

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | int | Yes | Unique question identifier |
| `question` | string | Yes | The question to ask the RAG system |
| `ground_truth` | string | Yes | Expected answer for evaluation |
| `source_documents` | list | Yes | List of source filenames (e.g., `["speech1.txt"]`) |
| `question_type` | string | No | Type: factual, comparative, conceptual, unanswerable |
| `answerable` | boolean | No | Whether question can be answered from corpus |

## 🎯 Usage

### Basic Usage

```bash
python evaluation.py
```

### Custom Parameters

```bash
python evaluation.py \
    --corpus_dir ./my_corpus \
    --test_dataset ./my_tests.json \
    --out_dir ./results \
    --k 10
```

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--corpus_dir` | `./corpus` | Directory containing corpus text files |
| `--test_dataset` | `./test_dataset.json` | Path to test questions JSON |
| `--out_dir` | `./eval_outputs` | Output directory for results |
| `--k` | `5` | Number of documents to retrieve (top-k) |

## 📊 Output Files

### 1. Combined Results (`test_results.json`)
Complete results for all chunking strategies in JSON format.

### 2. Strategy-Specific Results (`test_results_*.json`)
Detailed per-question results for each chunking strategy:
- Retrieved documents
- Generated answers
- All metric scores

### 3. Analysis Report (`results_analysis.md`)
Human-readable summary with:
- Aggregate metrics per strategy
- Best performing strategies
- Recommendations and failure mode analysis

## 📈 Metrics Explained

### Retrieval Metrics

- **Hit Rate**: Percentage of questions where correct document was retrieved
- **MRR (Mean Reciprocal Rank)**: Average of 1/rank of first relevant document (higher is better)
- **Precision@K**: Proportion of retrieved documents that are relevant

### Generation Quality Metrics

- **ROUGE-L**: Measures overlap between generated and reference answers (0-1)
- **BLEU**: Evaluates n-gram precision of generated text (0-1)
- **Cosine Similarity**: Semantic similarity using embeddings (0-1)

### Faithfulness Metrics

- **Faithfulness Proxy**: Percentage of generated text n-grams found in retrieved context (0-1)
  - High score = answer grounded in context
  - Low score = potential hallucination

## 🔧 Customization

### Adding New Chunking Strategies

Edit the `chunking_strategies` dictionary in `main()`:

```python
chunking_strategies = {
    "tiny_100_200": (100, 200),
    "small_200_300": (200, 300),
    "medium_500_600": (500, 600),
    "large_800_1000": (800, 1000),
    "xlarge_1200_1500": (1200, 1500),
}
```

### Changing Embedding Model

Modify the `model_name` variable in `main()`:

```python
model_name = "sentence-transformers/all-MiniLM-L6-v2"

```

### Changing LLM

Modify the `Ollama` initialization in `evaluate_for_chunk_setting()`:

```python
language_model = Ollama(model="mistral")  # Default

```

## 🐛 Troubleshooting

### Issue: All metrics are zero

**Cause**: Test dataset format mismatch or corpus files not found

**Solution**: 
1. Verify `source_documents` match actual filenames in `corpus/`
2. Check that `ground_truth` contains text from the corpus
3. Run diagnostic: check `eval_outputs/test_results_*.json` for retrieved documents

### Issue: LLM not responding

**Cause**: Ollama not running or model not installed

**Solution**:
```bash
# Start Ollama service
ollama serve

# In another terminal, verify model
ollama list
ollama pull mistral  # If not listed
```

### Issue: "ResourceTracker" warning at end

**Cause**: Harmless cleanup warning on Windows with multiprocessing

**Solution**: This doesn't affect results. To suppress, add to end of `main()`:
```python
import sys
sys.exit(0)
```

### Issue: Out of memory errors

**Cause**: Large corpus or too many chunks

**Solution**:
1. Use smaller chunking strategies
2. Reduce corpus size
3. Process fewer questions at a time
4. Use a lighter embedding model

## 📚 Example Results Interpretation

```markdown
## Chunk setting: medium_500_600
- Hit Rate: 0.880          # 88% questions retrieved correct document
- MRR: 0.756               # Correct doc usually in top 2 positions
- Precision@5: 0.450       # 45% of top-5 docs are relevant
- Avg ROUGE-L: 0.421       # Moderate overlap with reference answers
- Avg BLEU: 0.285          # Decent n-gram precision
- Avg CosineSim: 0.678     # Good semantic similarity
- Avg Faithfulness: 0.812  # 81% of answer grounded in context
```

**Interpretation**: This configuration has excellent retrieval (88% hit rate) and high faithfulness (81%), indicating answers are well-grounded. Moderate ROUGE/BLEU suggests paraphrasing rather than exact copying, which is often desirable.

## 🎓 Best Practices

1. **Ground Truth Quality**: Ensure `ground_truth` answers actually appear (or are paraphrased) in source documents
2. **Diverse Questions**: Include factual, comparative, and unanswerable questions
3. **Source Verification**: Double-check `source_documents` filenames match corpus exactly
4. **Iterative Testing**: Start with small corpus and few questions, then scale up
5. **Baseline First**: Run evaluation before optimizing to establish baseline metrics

## 📄 License

This evaluation framework is provided as-is for research and development purposes.

