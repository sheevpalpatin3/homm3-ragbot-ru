from h3rag.config import load_config
import torch
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, name, device, dtype, batch_size, query_prompt_name):
        self.name = name
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.query_prompt_name = query_prompt_name
        
        self.model = SentenceTransformer(self.name, device=self.device,
                                    model_kwargs={"torch_dtype": getattr(torch, self.dtype)})
        self.dim = self.model.get_embedding_dimension()

        
    def encode_documents(self, texts):
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=True)
        return vecs

    def encode_queries(self, queries):
        vecs = self.model.encode(queries, prompt_name=self.query_prompt_name, normalize_embeddings=True)
        return vecs