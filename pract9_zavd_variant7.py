import string
import nltk
from nltk.corpus import gutenberg, stopwords
from nltk.probability import FreqDist
from nltk.stem import PorterStemmer, WordNetLemmatizer
import matplotlib.pyplot as plt

# 1. Перевірка списку текстів та завантаження тексту варіанта 7
print("Доступні тексти Project Gutenberg:")
print(gutenberg.fileids())

text_name = 'burgess-busterbrown.txt'
words = gutenberg.words(text_name)

# 2. Кількість слів та унікальних слів (порівняння)
total_words = len(words)
unique_words_raw = len(set(words))
unique_words_lower = len(set(word.lower() for word in words))

print("\nКількість слів у тексті:", total_words)
print("Кількість унікальних слів (з урахуванням регістру):", unique_words_raw)
print("Кількість унікальних слів (у нижньому регістрі):", unique_words_lower)
print(
    "Частка унікальних слів (lower / total):",
    round(unique_words_lower / total_words, 4)
)

# 3. 10 найбільш уживаних слів у сирому тексті + стовпчаста діаграма
fdist_raw = FreqDist(words)
top_ten_raw = fdist_raw.most_common(10)

print("\n10 найбільш уживаних слів (до очищення):")
print(top_ten_raw)

labels_raw = [item[0] for item in top_ten_raw]
values_raw = [item[1] for item in top_ten_raw]

fig, ax = plt.subplots()
x_raw = range(len(labels_raw))
ax.bar(x_raw, values_raw)
ax.set_xticks(x_raw)
ax.set_xticklabels(labels_raw)
ax.set_title("Топ-10 слів у burgess-busterbrown.txt (до очищення)")
ax.set_xlabel("Токени")
ax.set_ylabel("Частота")
fig.set_figwidth(10)
fig.set_figheight(5)
plt.tight_layout()
plt.savefig("top10_raw.png")
plt.show()

# 4. Видалення стоп-слів і пунктуації + топ-10 + стовпчаста діаграма
stop_words = set(stopwords.words("english"))
without_stop_words = [
    word for word in words
    if word.lower() not in stop_words
]

table = str.maketrans('', '', string.punctuation)
stripped = [
    word.translate(table).lower()
    for word in without_stop_words
]
stripped = [
    word for word in stripped
    if word.isalpha()
]

fdist_clean = FreqDist(stripped)
top_ten_clean = fdist_clean.most_common(10)

print("\n10 найбільш уживаних слів після видалення стоп-слів і пунктуації:")
print(top_ten_clean)

labels_clean = [item[0] for item in top_ten_clean]
values_clean = [item[1] for item in top_ten_clean]

fig, ax = plt.subplots()
x_clean = range(len(labels_clean))
ax.bar(x_clean, values_clean)
ax.set_xticks(x_clean)
ax.set_xticklabels(labels_clean)
ax.set_title("Топ-10 слів у burgess-busterbrown.txt (без стоп-слів і пунктуації)")
ax.set_xlabel("Слова")
ax.set_ylabel("Частота")
fig.set_figwidth(10)
fig.set_figheight(5)
plt.tight_layout()
plt.savefig("top10_cleaned.png")
plt.show()

# 5. Стемінг (PorterStemmer) та лематизація (WordNetLemmatizer)
ps = PorterStemmer()
stemmed_words = [ps.stem(word) for word in stripped]
fdist_stem = FreqDist(stemmed_words)
top_ten_stem = fdist_stem.most_common(10)

print("\n10 найбільш уживаних слів після стемінгу (PorterStemmer):")
print(top_ten_stem)

lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(word) for word in stripped]
fdist_lemma = FreqDist(lemmatized_words)
top_ten_lemma = fdist_lemma.most_common(10)

print("\n10 найбільш уживаних слів після лематизації (WordNetLemmatizer):")
print(top_ten_lemma)