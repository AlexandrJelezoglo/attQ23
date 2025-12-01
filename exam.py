import random
from collections import defaultdict, Counter
import math

def load_corpus(filename):
    """Load and tokenize corpus from text file"""
    words = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            text = line.strip().lower()
            words.extend(text.split())
    return words

def build_ngram_model(words, n):
    """Build n-gram frequency model"""
    if n == 1:
        return Counter(words)
    
    ngrams = defaultdict(Counter)
    for i in range(len(words) - n + 1):
        if n == 2:
            context = words[i]
            next_word = words[i + 1]
        else:  # n == 3
            context = (words[i], words[i + 1])
            next_word = words[i + 2]
        ngrams[context][next_word] += 1
    return ngrams

def generate_unigram(model, length=100):
    """Generate text using unigram model"""
    words = list(model.keys())
    weights = list(model.values())
    return ' '.join(random.choices(words, weights=weights, k=length))

def generate_bigram(model, length=100):
    """Generate text using bigram model"""
    current = random.choice(list(model.keys()))
    result = [current]
    
    for _ in range(length - 1):
        if current not in model:
            current = random.choice(list(model.keys()))
        
        next_words = list(model[current].keys())
        weights = list(model[current].values())
        current = random.choices(next_words, weights=weights)[0]
        result.append(current)
    
    return ' '.join(result)

def generate_trigram(model, length=100):
    """Generate text using trigram model"""
    context = random.choice(list(model.keys()))
    result = list(context)
    
    for _ in range(length - 2):
        if context not in model:
            context = random.choice(list(model.keys()))
            result.extend(context)
        
        next_words = list(model[context].keys())
        weights = list(model[context].values())
        next_word = random.choices(next_words, weights=weights)[0]
        result.append(next_word)
        context = (context[1], next_word)
    
    return ' '.join(result)

def calculate_perplexity(test_words, model, n):
    log_prob = 0
    count = 0
    vocab_size = len(set(test_words))
    
    if n == 1:
        total = sum(model.values())
        for word in test_words:
            prob = (model.get(word, 0) + 1) / (total + vocab_size)  # Laplace
            log_prob += math.log(prob)
            count += 1
    
    elif n == 2:
        for i in range(len(test_words) - 1):
            context = test_words[i]
            next_word = test_words[i + 1]
            
            if context in model:
                total = sum(model[context].values())
                prob = (model[context].get(next_word, 0) + 1) / (total + vocab_size)
            else:
                prob = 1 / vocab_size
            
            log_prob += math.log(prob)
            count += 1
    
    else:  # n == 3
        for i in range(len(test_words) - 2):
            context = (test_words[i], test_words[i + 1])
            next_word = test_words[i + 2]
            
            if context in model:
                total = sum(model[context].values())
                prob = (model[context].get(next_word, 0) + 1) / (total + vocab_size)
            else:
                prob = 1 / vocab_size
            
            log_prob += math.log(prob)
            count += 1
    
    return math.exp(-log_prob / count)

# Main execution
words = load_corpus('corpus.txt')
print(f"Total words: {len(words)}")
print(f"Unique words: {len(set(words))}")

# Build models
unigram = build_ngram_model(words, 1)
bigram = build_ngram_model(words, 2)
trigram = build_ngram_model(words, 3)

print(f"Bigrams: {sum(len(v) for v in bigram.values())}")
print(f"Trigrams: {sum(len(v) for v in trigram.values())}")

# Generate text
print("\n=== UNIGRAM ===")
print(generate_unigram(unigram, 100))

print("\n=== BIGRAM ===")
print(generate_bigram(bigram, 100))

print("\n=== TRIGRAM ===")
print(generate_trigram(trigram, 100))

# Calculate perplexity
split = int(len(words) * 0.9)
test_words = words[split:]

print("\n=== PERPLEXITY ===")
print(f"Unigram: {calculate_perplexity(test_words, unigram, 1):.2f}")
print(f"Bigram: {calculate_perplexity(test_words, bigram, 2):.2f}")
print(f"Trigram: {calculate_perplexity(test_words, trigram, 3):.2f}")