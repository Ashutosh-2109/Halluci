from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware

# Import our custom modules
from extractor import extract_claims
from rag import retrieve_evidence
from nli import verify_claim_nli

app = FastAPI(title="Halluci API")

# Add CORS middleware so the Chrome extension can communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the extension ID
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalysisRequest(BaseModel):
    prompt: str
    response: str

class AnalysisResponse(BaseModel):
    score: float
    claims: List[dict]

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_response(request: AnalysisRequest):
    
    # 1. Extract claims from the AI's response
    claims_text = extract_claims(request.response)
    
    analyzed_claims = []
    total_risk = 0.0
    
    for claim in claims_text:
        # 2. Retrieve evidence from our RAG knowledge base
        # We fetch the top 1 most relevant snippet for simplicity
        evidence_list = retrieve_evidence(claim, top_k=1)
        evidence = evidence_list[0] if evidence_list else "No evidence found."
        
        # 3. Semantic Similarity + NLI Verification
        if evidence != "No evidence found.":
            nli_result = verify_claim_nli(claim, evidence)
            status = nli_result["status"]
            confidence = nli_result["confidence"]
        else:
            status = "Non-verifiable"
            confidence = 1.0
            
        # Risk penalty mapping
        # We increase the hallucination score if a claim is Contradicted or Uncertain
        if status == "Contradicted":
            total_risk += 1.0
        elif status == "Uncertain":
            total_risk += 0.5
        elif status == "Non-verifiable":
            total_risk += 0.2
            
        analyzed_claims.append({
            "text": claim,
            "status": status,
            "confidence": confidence,
            "evidence": evidence_list
        })
        
    # Calculate a normalized score (0.0 to 1.0)
    # Higher score = Higher risk of hallucination
    final_score = 0.0
    if len(claims_text) > 0:
        final_score = min(total_risk / len(claims_text), 1.0)
    
    return AnalysisResponse(
        score=final_score,
        claims=analyzed_claims
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
