try:
    import numpy as np  # type: ignore
except Exception:
    # Fallback minimal numpy-like utilities if numpy is not available.
    import random
    import math

    class _NumpyFallback:
        class random:
            @staticmethod
            def seed(s):
                random.seed(s)

            @staticmethod
            def normal(loc=0.0, scale=1.0, size=1):
                return [random.normalvariate(loc, scale) for _ in range(size)]

        @staticmethod
        def clip(arr, a_min, a_max):
            return [max(a_min, min(a_max, v)) for v in arr]

        @staticmethod
        def linspace(start, stop, num):
            if num == 1:
                return [start]
            step = (stop - start) / (num - 1)
            return [start + i * step for i in range(num)]

        @staticmethod
        def sqrt(x):
            return math.sqrt(x)

        pi = math.pi

        @staticmethod
        def exp(x):
            return math.exp(x)

    np = _NumpyFallback()
try:
    import pandas as pd  # type: ignore
except Exception:
    # Minimal pandas-like DataFrame fallback for environments without pandas
    class _PandasFallback:
        class DataFrame:
            def __init__(self, data, columns=None):
                # data expected to be a sequence of values or list of lists
                # if data is a single sequence, and columns provided, map accordingly
                if isinstance(data, dict):
                    self._data = data
                else:
                    # support data as a list of values with single column
                    if columns and len(columns) == 1:
                        self._data = {columns[0]: list(data)}
                    else:
                        # try to handle list of lists into columns
                        cols = columns or []
                        self._data = {}
                        if cols and all(hasattr(row, '__len__') for row in data):
                            for i, col in enumerate(cols):
                                self._data[col] = [row[i] for row in data]
                        else:
                            # fallback: single column named 0
                            self._data[0] = list(data)

            def __getitem__(self, key):
                return self._data[key]

            def __repr__(self):
                return f"DataFrame({self._data})"

    pd = _PandasFallback()
try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:
    # If matplotlib is not available, set plt to None and handle later at runtime.
    plt = None
try:
    # sklearn may not be installed in some environments; silence static analyzers
    # that can't resolve the module by ignoring type checks here.
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.metrics.pairwise import cosine_similarity  # type: ignore
except Exception:
    # Minimal fallback implementations if scikit-learn is not available.
    import math
    import collections

    class TfidfVectorizer:
        def __init__(self, stop_words=None):
            self.stop_words = set(stop_words) if isinstance(stop_words, (list, set)) else set()
            self.vocab_ = {}

        def _tokenize(self, doc):
            # simple whitespace + punctuation split
            tokens = [t.lower().strip(".,!?:;()[]{}\"'") for t in doc.split()]
            return [t for t in tokens if t and t not in self.stop_words]

        def fit_transform(self, docs):
            # build vocab
            df = collections.Counter()
            tfs = []
            for doc in docs:
                tokens = self._tokenize(doc)
                counts = collections.Counter(tokens)
                tfs.append(counts)
                for tok in counts.keys():
                    df[tok] += 1

            self.vocab_ = {tok: i for i, tok in enumerate(sorted(df.keys()))}
            N = len(docs)
            matrix = []
            for counts in tfs:
                vec = [0.0] * len(self.vocab_)
                for tok, c in counts.items():
                    i = self.vocab_[tok]
                    tf = c
                    idf = math.log((N + 1) / (df[tok] + 1)) + 1
                    vec[i] = tf * idf
                matrix.append(vec)
            return matrix

    def _cosine(u, v):
        num = sum(a * b for a, b in zip(u, v))
        suma = math.sqrt(sum(a * a for a in u))
        sumb = math.sqrt(sum(b * b for b in v))
        if suma == 0 or sumb == 0:
            return 0.0
        return num / (suma * sumb)

    def cosine_similarity(a, b):
        # a and b are lists of vectors; return matrix of similarities
        mat = []
        for u in a:
            row = []
            for v in b:
                row.append(_cosine(u, v))
            mat.append(row)
        return mat

def calculate_tfidf_similarity(resume_text: str, job_description: str) -> float:
    """
    Calculates the classic TF-IDF Cosine Similarity score.
    """
    try:
        if not resume_text.strip() or not job_description.strip():
            return 0.0
            
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform([resume_text, job_description])
        similarity_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
        score = similarity_matrix[0][0] * 100
        return round(score, 2)
    except Exception as e:
        print(f"Error calculating TF-IDF: {e}")
        return 0.0

def generate_competition_plot(match_score: float):
    """
    Generates a classic Matplotlib figure showing a normal distribution curve.
    """
    if plt is None:
        raise ImportError("matplotlib is required to generate plots. Install it or run without plotting.")

    np.random.seed(42)
    simulated_scores = np.random.normal(loc=60, scale=15, size=1000)
    simulated_scores = np.clip(simulated_scores, 0, 100)
    
    df = pd.DataFrame(simulated_scores, columns=['Score'])
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    ax.hist(df['Score'], bins=30, density=True, alpha=0.5, color='#4A90E2', label="Other Applicants")
    
    xmin, xmax = ax.get_xlim()
    x = np.linspace(xmin, xmax, 100)
    p = (1 / (15 * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - 60) / 15) ** 2)
    ax.plot(x, p, 'k', linewidth=2, color='#1A1A1A')
    
    ax.axvline(match_score, color='red', linestyle='dashed', linewidth=2.5, label=f"Your Score ({match_score})")
    
    ax.set_title("Applicant Score Distribution", fontsize=14, fontweight='bold')
    ax.set_xlabel("Match Score (0-100)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    
    return fig
