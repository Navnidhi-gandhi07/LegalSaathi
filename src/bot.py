import torch
import faiss
import numpy as np
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer, CrossEncoder
from src.config import (
    RETRIEVER_MODEL_ID,
    RERANKER_MODEL_ID,
    LLM_MODEL_ID,
    MAX_NEW_TOKENS,
    TOP_K_RETRIEVAL,
    TOP_K_RERANK,
)

class NyayaSetuBot:
    def __init__(self, knowledge_base):
        self.knowledge_base = knowledge_base
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"✅ Bot initializing on device: {self.device}")
        
        self._load_models()
        self._build_vector_db()

    def _load_models(self):
        print("    > Loading Retriever, Reranker, and LLM...")
        
        # 1. Retriever
        self.retriever_model = SentenceTransformer(
            RETRIEVER_MODEL_ID, device=self.device
        )
        
        # 2. Reranker
        self.reranker_model = CrossEncoder(
            RERANKER_MODEL_ID, max_length=512, device=self.device
        )

        # 3. LLM (4-bit, GPU safe)
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        self.llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_ID,
            quantization_config=quant_config,
            device_map={"":0},     # 🔑 CRITICAL FIX
            
        )

        self.llm_model.eval()

    def _build_vector_db(self):
        if not self.knowledge_base:
            print("❌ Knowledge Base is empty.")
            return
            
        embeddings = self.retriever_model.encode(
            self.knowledge_base,
            convert_to_tensor=True,
            show_progress_bar=False
        )
        self.vector_index = faiss.IndexFlatL2(embeddings.shape[1])
        self.vector_index.add(embeddings.cpu().numpy())
        print("    ✅ Vector database built successfully")

    def retrieve_and_rerank(self, query):
        query_embedding = self.retriever_model.encode(
            [query], convert_to_tensor=True
        ).cpu().numpy()

        _, indices = self.vector_index.search(
            query_embedding, TOP_K_RETRIEVAL
        )
        initial_docs = [self.knowledge_base[i] for i in indices[0]]
        
        rerank_pairs = [[query, doc] for doc in initial_docs]
        scores = self.reranker_model.predict(rerank_pairs)
        
        ranked = sorted(
            zip(initial_docs, scores),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [doc for doc, _ in ranked[:TOP_K_RERANK]]

    def generate(self, query, context, language_name):
        prompt = f"""<start_of_turn>user
You are 'LegalSathi', an expert Indian Legal Advisor.
Answer STRICTLY using the provided context.

Rules:
1. Cite sections if mentioned.
2. If not found, say "Information not available in the provided documents."
3. Respond only in {language_name}.

CONTEXT:
{" ".join(context)}

QUESTION:
{query}<end_of_turn>
<start_of_turn>model
"""

        inputs = self.llm_tokenizer(
            prompt, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.llm_model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=False,     # 🔑 CRITICAL FIX
                eos_token_id=self.llm_tokenizer.eos_token_id,
            )

        generated = outputs[0, inputs.input_ids.shape[1]:]
        response = self.llm_tokenizer.decode(
            generated, skip_special_tokens=True
        )

        # 🔑 MEMORY CLEANUP FOR MULTILINGUAL LOOP
        del inputs, outputs
        torch.cuda.empty_cache()
        gc.collect()

        return response

    def run_pipeline(self, query_text, language_code):
        from src.config import LANGUAGE_OPTIONS
        lang_name = LANGUAGE_OPTIONS.get(language_code, "English")
        
        reranked_docs = self.retrieve_and_rerank(query_text)
        if not reranked_docs:
            return "Sorry, I could not find relevant legal documents."
            
        return self.generate(query_text, reranked_docs, lang_name)

    def get_model_info(self):
        return {
            "device": self.device,
            "kb_size": len(self.knowledge_base),
            "llm": LLM_MODEL_ID,
        }
