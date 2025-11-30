from mpmath import limit
from networkx.algorithms.cluster import clustering
from qdrant_client.http.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
from transformers.commands.chat import chat_command_factory
from qdrant_client import QdrantClient

# qdrant
qdrant = QdrantClient("localhost")

if not qdrant.collection_exists(collection_name='destinations'):
    qdrant.create_collection(
        collection_name='destinations',
        vectors_config=VectorParams(
            size=768, # size of vectors
            distance=Distance.DOT # dot product of vectors
            # distance=Distance.COSINE
        )
    )

# Knowledge Base - RAG System - Retrieved Augmented Generated System
descriptions = [
    "Maldives, Maldives: A tropical paradise with pristine beaches. Activities are Snorkeling, Scuba diving, Relaxing on the beach.",
    "Paris, France: The City of Love, famous for its iconic landmarks and art. Activities are Eiffel Tower visit, Louvre Museum, Seine River cruise.",
    "Maui, Hawaii: A beautiful island with stunning beaches and lush landscapes. Activities are Surfing, Hiking, Whale watching.",
    "Cancun, Mexico: A popular beach destination with crystal-clear waters. Activities are Swimming, Snorkeling, Exploring Mayan ruins.",
    "Tokyo, Japan: A vibrant metropolis with a mix of modern and traditional attractions. Activities are Shibuya crossing, Tokyo Disneyland, Tsukiji Fish Market.",
    "Banff National Park, Canada: A breathtaking national park with stunning mountain scenery. Activities are Hiking, Wildlife spotting, Canoeing.",
    "Norwegian Fjords, Norway: A picturesque region with majestic fjords and waterfalls. Activities are Fjord cruises, Hiking, Kayaking.",
    "New York City, USA: The Big Apple, known for its skyscrapers, museums, and diverse culture. Activities are Times Square, Central Park, Statue of Liberty visit.",
    "Plitvice Lakes National Park, Croatia: A natural wonderland with cascading lakes and waterfalls. Activities are Walking trails, Boat rides, Wildlife watching.",
    "HAK Leibnitz: A bold and cold place only the lowest of the lowest levels of society got to. The best thing to do there is leave."
]

# Sentence Transformer
model = SentenceTransformer('all-mpnet-base-v2')

destinations = []

for description in descriptions:
    parts = description.split(': ')
    destinations.append(
        {
            "Name": parts[0],
            "Description": parts[1],
            "Embedding": model.encode(parts[1])
        }
    )

points = []

for i, destination in enumerate(destinations):
    points.append(
        PointStruct(
            id=i,
            vector=destination['Embedding'].tolist(),
            payload={
                "destination": destination['Name']
            }
        )
    )

operational_info = qdrant.upsert(
    collection_name='destinations',
    wait=True,
    points=points
)

search_values = [
    "My next holidays should be in a sunny place with a nice beach",
    "I want to see beautiful nature",
    "I next summer I would like to go skiing",
    "In next sumer I would like to visit a famous city with a lot of culture",
    "I want to die..."
]

number = 3

search_embedding = model.encode(search_values[number])

data = {
    "Name": [],
    "Similarity": []
}

'''
for destination in destinations:
    similarity = np.dot(search_embedding, destination["Embedding"])
    data["Name"].append(destination["Name"] + "->" + destination["Description"])
    data["Similarity"].append(similarity)
'''

search_result = qdrant.query_points(
    collection_name='destinations',
    query_vector=model.encode(search_values),
    limit=3
)

print(f"Search: {search_values[number]}")
# print(pd.DataFrame(data).sort_values(by="Similarity", ascending=False))

from string import Template

t = Template(
    '''
You are a helpful assistant in a travel agency. Customers are describing what they want to do in their vacations.
Make suggestions based on the subscription provided below. Only use the provided descriptions.
Do not use other information source!

If you can not generate a meaningful answer on the given descriptions, say "Sorry, I can not help you with that".

========
$options
========
    '''
)

sorted_result = pd.DataFrame(data).sort_values(by="Similarity", ascending=False)

system_prompt = t.substitute(options='\n\n'.join(search_result))

# print(system_prompt)

from ollama import Client

# LLM
client = Client(host='http://localhost:11434/')

chat_completion = client.chat(
    model='phi3:mini-4k', # use the correct model
    messages=[
        {
            'role': 'system',
            'content': system_prompt
        },
        {
            'role': 'user',
            'content': search_values[number]
        }
    ]
)

print(chat_completion['message']['content'])