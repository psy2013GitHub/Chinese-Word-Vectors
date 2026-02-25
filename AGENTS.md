# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

Chinese-Word-Vectors is a Python CLI-only research toolkit for evaluating Chinese word embeddings using analogy benchmarks (CA8). There are no web services, databases, or Docker containers — just three standalone Python evaluation scripts.

### Dependencies

Python 3.x with `numpy`, `scipy`, and `tqdm`. Installed via `pip install numpy scipy tqdm`.

### Running the evaluation scripts

The project has three evaluation scripts in `evaluation/`. All require a word vector file (not included in the repo — multi-GB files hosted externally). For testing purposes, generate sample vectors using random data covering the words in `testsets/CA8/`.

- **Dense vectors:** `python evaluation/ana_eval_dense.py -v <vector_file> -a testsets/CA8/morphological.txt`
- **Large dense vectors (chunked):** `python evaluation/ana_eval_dense_large.py --analogy testsets/CA8/morphological.txt --vector <vector_file> -c 1000000 -d <dim> --header -s ' '`
- **Sparse vectors (PPMI):** `python evaluation/ana_eval_sparse.py -v <vector_file> -a testsets/CA8/morphological.txt`

Replace `morphological.txt` with `semantic.txt` for semantic evaluation.

### Gotchas

- The `embedding_sample/` directory with sample vector files is not committed to the repo. If you need test vectors, generate them (see README example commands or create random vectors covering words in `testsets/CA8/`).
- The `ana_eval_dense_large.py` script requires explicit `--header`, `-d` (dimension), and `-s` (separator) flags unlike the simpler `ana_eval_dense.py`.
- There is no `requirements.txt` or formal dependency declaration in this repo; dependencies must be installed manually.
- There are no linting, testing, or build tools configured — this is a minimal research project.
