import os
from django.shortcuts import render
from django.http import HttpResponse
from django.views import View
from typing import List, Dict, Any
import spacy
from sentence_transformers import SentenceTransformer, util
import numpy as np
from google import genai

nlp = spacy.load("en_core_web_sm")  
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
corpus = [
    "I deployed to Azure last week.",
    "This app uses Django and MS SQL Server.",
    "I like building AI projects.",
    "Our team is migrating data to AWS cloud services.",
    "Machine learning models need a lot of training data.",
    "I enjoy working with PyTorch and TensorFlow.",
    "Azure DevOps pipelines automate deployment.",
    "Front-end development is done using React.",
    "We analyzed customer reviews using NLP techniques.",
    "Serverless functions in AWS are cost-efficient."
    ]

def index(request):
    msg = "Analyzing what you wrote..."
    return render(request, 'home.html', {'message': msg})


def generate_summary(topic: list[str]) -> str:

        prompt = f"Please provide a 3-sentence summary of the following topic: {topic}"
        system_instruction = (
        "You are a helpful and concise summary agent. "
        "Your responses must be short, factual, and easy to read. "
        "Do not include any introductory phrases like 'The summary is...'"
        "You will be given some data, read that and present it in a presentable manner",
        "You will get only two inputs",
        "The first input data given to you is an output of NLP analysis including entities, tokens, embeddings, and sentence similarities.",
        "The second input data given to you should start with 'The semantic search shows: ' as it is an output of semantic search including top-k relevant results from a corpus for a given query."
        )
        GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
        
        client = genai.Client(api_key=GOOGLE_API_KEY)
        response = client.models.generate_content(
                model='gemini-2.5-flash', 
                contents=prompt,
                config={"system_instruction": system_instruction}
        )

        return response.text

def analyze(request):
    if request.method == 'POST':
        sample_text = request.POST.get('sample_text')
        if not sample_text:
            return render(request, 'home.html', {'summary': "No text provided."})
        """"
        sample_text = [sample_text.strip()] 
        """
        results = []
        
        
        doc = nlp(sample_text)
        sentences = [sent.text.strip() for sent in doc.sents]

            # Entities
        entities = [
                {"text": ent.text, "label": ent.label_, "start": ent.start_char, "end": ent.end_char}
                for ent in doc.ents
            ]

            # POS / dependency
        tokens = [
                {"text": token.text, "lemma": token.lemma_, "pos": token.pos_, "dep": token.dep_, "head": token.head.text}
                for token in doc
            ]

            # Embeddings
        sent_embs = embed_model.encode(sentences, convert_to_tensor=True)
        doc_emb = embed_model.encode(sample_text, convert_to_numpy=True)

            # Sentence similarity (just within this text)
        sim_matrix = util.cos_sim(sent_embs, sent_embs).cpu().numpy()

        
        # Store result for this text
        results.append({
                "text": sample_text,
                "sentences": sentences,
                "entities": entities,
                "tokens": tokens,
                "doc_embedding_shape": doc_emb.shape,
                "sentence_similarity_matrix_sample": sim_matrix.tolist()[:3]  # small preview
                })
        analysis = generate_summary(results)
        context = {
            'results': results,
            'summary': analysis,
        }
    return render(request, 'home.html', context)

def semantic_search_view(request):
    if request.method == 'POST':
        all_results = []  # store results for each query
        queries = request.POST.get('sample_text')
        top_k = int(request.POST.get('top_k', 3))   
        corpus_embs = embed_model.encode(corpus, convert_to_tensor=True)  # encode once
        if not queries:
            return render(request, 'home.html', {'sem_summary': "No query text provided."})

        queries = [queries.strip()]
        all_results = []
        for query in queries:
            q_emb = embed_model.encode(query, convert_to_tensor=True)
            scores = util.cos_sim(q_emb,corpus_embs)[0]
            top_results = util.semantic_search(q_emb, corpus_embs, top_k=top_k)[0]
            query_results = [
                {
                    "query": query,
                    "corpus_idx": r["corpus_id"],
                    "score": float(r["score"]),
                    "text": corpus[r["corpus_id"]]
                } for r in top_results
            ]
            all_results.append(query_results)
        sem_analysis = generate_summary(all_results)    

        context = {
            'all_results': all_results,
            'sem_summary': sem_analysis,
            }
    return render(request, 'home.html', context)
    

