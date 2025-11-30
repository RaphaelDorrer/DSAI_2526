from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np

model = SentenceTransformer("all-mpnet-base-v2")

word = ["dog", "cat", "animal", "house", "castle", "hotdog", "python", "programming", "snake", "train", "tractor", "food", "gaming"]

# Vectors from words
embeddings = [model.encode(w) for w in word]

# print(len(embeddings[0])) # 768 Dimensions
# print(embeddings[0][0].dtype) # float32 (each value)

comparison = {
    'word': [],
    'cosine similarity': []
}

comparison_word = model.encode('food')

for i in range(0, len(word)):
    similarity = np.dot(comparison_word, embeddings[i])

    comparison['word'].append(word[i])
    comparison['cosine similarity'].append(similarity)

print(pd.DataFrame(comparison))

# ----

sentences = [
    # Although sentences 1 and 2 use different words (soccer, football),
    # the cosine similarity of 1 and 2 is higher compared to 1 and 3 because
    # the meaning of 1 and 2 is more similar.
    [
        "I enjoy playing soccer on weekends.",
        "Football is my favorite sport. Playing it on weekends with friends helps me to relax.",
        "In Austria, people often watch soccer on TV on weekends.",
    ],
    # Here we test whether the OpenAI embedding model "understands", that the
    # contextual meaning of "Java" is different in sentences 1 and 2. Therefore,
    # the cosine similarity of 1 and 3 is higher as both are programming-related.
    [
        "He is interested in Java programming.",
        "He visited Java last summer.",
        "He recently started learning Python programming.",
    ],
    # The next example deals with negation handling. All three sentences are
    # about whether someone likes going to the gym. Sentences 1 and 3 are positive
    # (i.e. like training in the gym), while 2 is not. Therefore, 1 and 3 have
    # a higher cosine similarity.
    [
        "I like going to the gym.",
        "I don't like going to the gym.",
        "I don't dislike going to the gym.",
    ],
    # Let's take a look at ideomatic expressions. Sentences 1 and 2 have very
    # similar meaning. 3 also contains "cats and dogs", but the meaning is different.
    # As a result, cosine similarity between 1 and 2 is higher.
    [
        "It's raining cats and dogs.",
        "The weather is very bad, it's pouring outside.",
        "Cats and dogs don't go outside when it rains.",
    ],
    # The last example demonstrates knowledge of the pre-trained models. Berry Harris is
    # a well-known teacher in Jazz. Using "the 6th on the 5th" is typical for him.
    # One must know Berry Harris and the musical theory that he has tought to
    # understand the similarity of the sentences 1 and 2. OpenAI embeddings
    # do not understand that.
    [
        "I like how Barry Harris described Jazz theory.",
        "Playing the 6th on the 5th is an important concept that you must understand.",
        "My friends Barry and Harris often visit me to play computer games.",
    ],
]

def compare(str1, str2):
    return np.dot(model.encode(str1), model.encode(str2))

for sentence in sentences:
    print("Similarity between first and second: ", compare(sentence[0], sentence[1]))
    print("Similarity between first and third:  ", compare(sentence[0], sentence[2]))
