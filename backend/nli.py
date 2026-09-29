from transformers import pipeline

# We load the pre-trained DeBERTa NLI model.
# Note: On the first run, this might take a minute to download (~500MB).
nli_model = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-small")

def verify_claim_nli(claim: str, evidence: str) -> dict:
    """
    Takes a claim and evidence, and runs them through the NLI model.
    Returns the status (Supported, Contradicted, Uncertain) and the confidence score.
    """
    # For cross-encoders, we format input as "premise" and "hypothesis"
    # premise = evidence, hypothesis = claim
    result = nli_model({"text": evidence, "text_pair": claim})
    
    label = result['label'].lower()
    score = result['score']
    
    if "entail" in label or label == "label_1":
        status = "Supported"
    elif "contradict" in label or label == "label_0":
        status = "Contradicted"
    else:
        status = "Uncertain"
        
    return {
        "status": status,
        "confidence": score
    }
