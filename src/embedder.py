"""
英文语义嵌入器（用于 O 型开放推荐的主题相关性判定）。

评审意见 #7：GT 与 Crossref/OpenAlex 返回的标题都是英文，
中文嵌入模型 bge-small-zh-v1.5 对英文短标题表征较弱，
故改用 all-MiniLM-L6-v2（80MB 级，CPU 推理足够）。
"""
import os

MODEL_NAME = os.environ.get("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class Embedder:
    def __init__(self, model_name=None):
        self.model_name = model_name or MODEL_NAME
        self._model = None
        self._cache = {}

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts):
        texts = list(texts)
        miss = [t for t in texts if t not in self._cache]
        if miss:
            vecs = self.model.encode(miss, normalize_embeddings=True,
                                     show_progress_bar=False)
            for t, vec in zip(miss, vecs):
                self._cache[t] = vec
        import numpy as np
        return np.array([self._cache[t] for t in texts])

    def cos(self, a, b):
        """
        两段文本的余弦相似度。

        注意：encode() 返回形状为 (n_texts, dim) 的二维数组，
        而 sentence-transformers 在 normalize_embeddings=True 下已把
        每个向量归一化到单位长度，故点积即为余弦相似度。
        这里必须对整条向量求点积；若误写成 np.dot(va[0], vb[0])，
        取到的只是两个向量的第 0 个分量（标量），结果会退化到 ±1e-3 量级，
        从而使所有语义阈值判定全部失效。
        """
        import numpy as np
        vecs = self.encode([a, b])
        return float(np.dot(vecs[0], vecs[1]))

    def cos_batch(self, a, bs):
        """a 对多个 b 的余弦相似度，返回 list"""
        import numpy as np
        va = self.encode([a])[0]
        vb = self.encode(bs)
        return [float(np.dot(va, x)) for x in vb]
