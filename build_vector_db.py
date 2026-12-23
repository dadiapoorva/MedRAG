from sentence_transformers import SentenceTransformer
import faiss
import pickle

# Load model
model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)

# Read knowledge file
with open(
    'knowledge/medical_data.txt',
    'r',
    encoding='utf-8'
) as file:

    text = file.read()

# Split into chunks
chunks = text.split("\n\n")

# Create embeddings
embeddings = model.encode(chunks)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

# Save index
faiss.write_index(
    index,
    'medical_index.faiss'
)

# Save chunks
with open(
    'medical_chunks.pkl',
    'wb'
) as f:

    pickle.dump(chunks, f)

print("Vector Database Created Successfully")