from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Initialize embedding model (runs locally)
# all-MiniLM-L6-v2 is fast and produces 384-dimensional embeddings
encoder = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize in-memory Qdrant instance for demonstration
# In production, connect to a running Qdrant cluster (e.g., Qdrant Cloud or local Docker container)
qdrant = QdrantClient(":memory:")

COLLECTION_NAME = "knowledge_base"

# Create collection
qdrant.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# Populate with mock knowledge for testing
# Ideally, this would be chunked paragraphs from Wikipedia, official docs, etc.
mock_knowledge_base = [
    "The Apollo 11 moon landing occurred on July 20, 1969, with Neil Armstrong and Buzz Aldrin.",
    "Python was created by Guido van Rossum and first released in 1991.",
    "Paris is the capital and most populous city of France.",
    "Water is a chemical compound with the chemical formula H2O.",
    "Albert Einstein developed the theory of relativity, one of the two pillars of modern physics.",
    "GPT-4 is a large multimodal model created by OpenAI."
]

points = []
for i, text in enumerate(mock_knowledge_base):
    vector = encoder.encode(text).tolist()
    points.append(PointStruct(id=i, vector=vector, payload={"text": text}))

qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

def retrieve_evidence(claim: str, top_k: int = 1) -> list[str]:
    """
    Given a claim, search the vector DB for the most semantically similar evidence.
    """
    vector = encoder.encode(claim).tolist()
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=top_k
    ).points
    
    # Return a list of the text payloads from the top K matches
    return [hit.payload["text"] for hit in results]
